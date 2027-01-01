"""
Helpers for the prestage JSONs (prestage_output/processor_samples_<year>_NanoAODv<N>[_<tag>].json).

A prestage JSON maps sample name -> {"files": ..., "metadata": ...}, plus one top-level
"_provenance" block that records, once per file, which prestage run (commit, dirty flag,
git-diff file, timestamp) produced which samples. Keys starting with "_" are not samples:
readers go through samples_only() / load_samples().

Not a script; imported by run_prestage.py, run_stage1.py and the prestage tools in scripts/.
"""
import json

PROVENANCE_KEY = "_provenance"
_RUN_FIELDS = ("timestamp", "commit", "dirty", "diff_file")


def samples_only(prestage):
    """The sample entries of a loaded prestage JSON (drops the "_"-prefixed bookkeeping keys)."""
    return {k: v for k, v in prestage.items() if not k.startswith("_")}


def load_samples(path):
    """Load a prestage JSON and return only its samples."""
    with open(path) as f:
        return samples_only(json.load(f))


def _run_key(run):
    return str(run.get("timestamp") or run.get("commit") or "unknown")


def provenance_runs(prestage):
    """{run key: {timestamp, commit, dirty, diff_file, samples: [...]}} of a loaded prestage JSON.

    Older JSONs carry the run info in every sample's metadata["provenance"]; those are grouped
    into runs here, so merging into an old file converts it.
    """
    runs = {k: {**v, "samples": list(v.get("samples", []))} for k, v in prestage.get(PROVENANCE_KEY, {}).items()}
    for name, sample in samples_only(prestage).items():
        legacy = sample.get("metadata", {}).get("provenance")
        if not legacy:
            continue
        key = _run_key(legacy)
        entry = runs.setdefault(key, {f: legacy.get(f) for f in _RUN_FIELDS} | {"samples": []})
        if name not in entry["samples"]:
            entry["samples"].append(name)
    return runs


def with_run_provenance(prestage, run, sample_names):
    """Return `prestage` with `run` recorded once at top level for `sample_names`.

    Samples re-made by this run are removed from older runs' lists; runs left with no
    sample are dropped. Per-sample metadata["provenance"] (old format) is removed.
    """
    sample_names = sorted(sample_names)
    runs = provenance_runs(prestage)
    for entry in runs.values():
        entry["samples"] = [s for s in entry["samples"] if s not in sample_names]
    runs[_run_key(run)] = {f: run.get(f) for f in _RUN_FIELDS} | {"samples": sample_names}
    present = set(samples_only(prestage))
    for entry in runs.values():
        entry["samples"] = sorted(s for s in entry["samples"] if s in present)
    runs = {k: v for k, v in sorted(runs.items()) if v["samples"]}

    out = {}
    for name, sample in samples_only(prestage).items():
        meta = {k: v for k, v in sample.get("metadata", {}).items() if k != "provenance"}
        out[name] = {**sample, "metadata": meta}
    out[PROVENANCE_KEY] = runs
    return out


def merged_provenance(sources, sample_names):
    """Top-level provenance for a JSON assembled from other prestage JSONs (e.g. the lumi split):
    the source runs, restricted to `sample_names`."""
    runs = {}
    for prestage in sources:
        for key, entry in provenance_runs(prestage).items():
            kept = [s for s in entry["samples"] if s in sample_names]
            if kept:
                merged = runs.setdefault(key, {**entry, "samples": []})
                merged["samples"] = sorted(set(merged["samples"]) | set(kept))
    return runs
