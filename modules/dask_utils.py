# ------------------------------------------------------------------
# Dask client helper
# ------------------------------------------------------------------
from modules.utils import logger

def get_dask_client(
    use_gateway: bool = False,
    n_workers: int = 12,
    threads_per_worker: int = 1,
    memory_limit: str = "10 GiB",
    cluster_index: int = 0,
):
    """
    Create or reuse a Dask client (local or gateway).
    """
    if use_gateway:
        import os

        from dask_gateway import Gateway
        logger.info("Creating new Dask Gateway client")
        # address/proxy come from the AF-preset DASK_GATEWAY__ADDRESS / __PROXY_ADDRESS (old -k8s hosts are gone)
        gateway = Gateway()
        clusters = gateway.list_clusters()
        if not clusters:
            raise RuntimeError("No Dask Gateway clusters available")
        client = gateway.connect(clusters[cluster_index].name).get_client()
        xrd_env = {
            "XRD_REQUESTTIMEOUT": "900",
            "XRD_STREAMTIMEOUT": "900",
            "XRD_CONNECTIONRETRY": "16",
            "XRD_REDIRECTLIMIT": "16",
            "XRD_CONNECTIONWINDOW": "120",
            "XRD_TIMEOUTRESOLUTION": "5",
        }
        # Apply on the workers (existing behavior) and also on this driver
        # process, since some remote I/O (e.g. any XRootD access that happens
        # before/outside the distributed task graph) runs here, not on workers.
        client.run(lambda env=xrd_env: __import__("os").environ.update(env))
        os.environ.update(xrd_env)
    else:
        from distributed import Client
        logger.info("Creating new local Dask client")
        client = Client(
            n_workers=n_workers,
            threads_per_worker=threads_per_worker,
            processes=True,
            memory_limit=memory_limit,
        )

    logger.info(f"Created Dask client: {client}")
    return client


def close_dask_client():
    """Close the current Dask client if it exists."""
    from distributed import Client
    try:
        client = Client.current()
        client.close()
        logger.info("Closed Dask client")
    except ValueError:
        logger.info("No Dask client to close")


def enable_safe_coffea_progress():
    """
    Work around a coffea bug (2026.5, 2026.11): Dask reports a cancelled task (e.g. its cluster went away) as an
    error with exception=None, and RichProgressBar._draw_stop then raises AttributeError on
    exception.__traceback__, hiding the real error. Print a warning instead and let the task result raise it.
    """
    from coffea.processor import _dask
    from distributed.core import clean_exception

    if getattr(_dask.RichProgressBar, "_copperhead_safe", False):
        return
    original = _dask.RichProgressBar._draw_stop

    def _draw_stop(self, remaining, all, status, exception=None, **kwargs):
        if status == "error" and clean_exception(exception)[1] is None:
            self.pbar.console.print("[yellow]A Dask task ended without an exception (cancelled, or the cluster "
                                    "went away?); the real error comes from the task result.")
            self.pbar.stop()
            return
        original(self, remaining, all, status, exception=exception, **kwargs)

    _dask.RichProgressBar._draw_stop = _draw_stop
    _dask.RichProgressBar._copperhead_safe = True
