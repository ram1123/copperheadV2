import os

import awkward as ak
from coffea.processor import ProcessorABC

from src.stage1.cutflow_io import write_cutflow_outputs
from src.stage1.lumi_io import write_processed_lumis


class CopperheadRunnerAdapter(ProcessorABC):
    """
    Adapter for coffea.processor.Runner.
    Stores only JSON-serialisable config — no EventProcessor instance,
    no awkward behaviors — so dask can pickle this class cleanly.
    EventProcessor is reconstructed fresh on each worker call.
    """

    def __init__(
        self,
        config,
        dataset_yaml_file,
        save_path,
        log_level=None,
        test_mode=False,
        isCutflow=False,
    ):
        # Store only plain picklable data — NO EventProcessor instance
        self._config = self._normalize_config(config)
        self._dataset_yaml_file = dataset_yaml_file
        self._save_path = save_path
        self._log_level = log_level
        self._test_mode = test_mode
        self._isCutflow = isCutflow

    @staticmethod
    def _normalize_config(config):
        """
        Accept either the plain config dict or an EventProcessor-like object
        carrying a `.config` dict.
        """
        if isinstance(config, dict):
            return dict(config)

        cfg = getattr(config, "config", None)
        if isinstance(cfg, dict):
            return dict(cfg)

        raise TypeError(
            "CopperheadRunnerAdapter expected a config dict or an object with "
            f"a dict-like .config attribute, got {type(config).__name__}"
        )

    def process(self, events):
        # Reconstruct EventProcessor fresh on the worker — avoids pickling behaviors
        from modules.utils import logger
        from src.copperhead_processor import EventProcessor

        if self._log_level is not None:
            logger.setLevel(self._log_level)

        self._check_prestage_metadata(events, logger)

        processor = EventProcessor(
            self._config,
            test_mode=self._test_mode,
            isCutflow=self._isCutflow,
        )

        out_collections, n_processed = processor.process(
            events, dataset_yaml_file=self._dataset_yaml_file
        )

        os.makedirs(self._save_path, exist_ok=True)

        out_collections["fraction"] = (
            events.metadata["fraction"] * ak.ones_like(out_collections["event"])
        )
        skim_zip = ak.zip(out_collections, depth_limit=1)

        shard_id = self._build_shard_id(events)
        parquet_path = os.path.join(self._save_path, f"part_{shard_id}.parquet")
        ak.to_parquet(skim_zip, parquet_path)

        if self._isCutflow and hasattr(processor, "cutflow"):
            write_cutflow_outputs(
                processor.cutflow,
                processor.cutflow_names,
                self._save_path,
                events.metadata["dataset"],
                shard_id,
            )

        # "processed lumi" tracking for data only to ensure the processed lumi matches
        # the golden json. It is built from the raw input events of this chunk, not
        # the post-selection skim, so it reflects what was actually read/run over.
        # Per-shard files get merged + range-compressed by scripts/build_processed_lumi_json.py.
        if not events.metadata.get("is_mc", True):
            write_processed_lumis(
                events.run,
                events.luminosityBlock,
                self._save_path,
                events.metadata["dataset"],
                shard_id,
            )

        result = {
            "__n_processed__": int(n_processed),
            "__written_files__": 1,
        }
        return result

    @staticmethod
    def _check_prestage_metadata(events, logger):
        """
        When chunk ranges come from the prestage JSON instead of coffea opening each file, a stale
        entry count would silently drop events. Compare against the file this chunk already has open.
        """
        metadata = getattr(events, "metadata", {}) or {}
        expected = metadata.get("prestage_numentries")
        if expected is None:
            return
        try:
            fhandle = events.attrs["@events_factory"].file_handle
            actual = fhandle[metadata["treename"]].num_entries
            actual_uuid = str(fhandle.file.uuid)
        except Exception as exc:
            raise RuntimeError(
                    f"Cannot validate prestage metadata for {metadata.get('filename')}. "
                    "Set STAGE1_PREPROCESS_FROM_PRESTAGE=0 to use coffea preprocessing."
            ) from exc
        if actual != expected or actual_uuid != metadata.get("fileuuid"):
            raise RuntimeError(
                f"Prestage metadata is stale for {metadata.get('filename')}: num_entries "
                f"{expected} (prestage) vs {actual} (file), uuid {metadata.get('fileuuid')} vs {actual_uuid}. "
                "Re-run prestage, or set STAGE1_PREPROCESS_FROM_PRESTAGE=0."
            )

    def postprocess(self, accumulator):
        return accumulator

    @staticmethod
    def _build_shard_id(events):
        metadata = getattr(events, "metadata", {}) or {}
        filename = os.path.basename(str(metadata.get("filename", "chunk")))
        file_stem = os.path.splitext(filename)[0].replace(".", "_")
        entry_start = metadata.get("entrystart", 0)
        entry_stop = metadata.get("entrystop", 0)
        return f"{file_stem}_{entry_start}_{entry_stop}"
