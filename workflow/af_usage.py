#!/usr/bin/env python3
"""
What the user has in use on the Purdue AF now and over time, for the Snakemake status page: Ray GPUs,
CPU cores and memory of this session, their Ray job and their Dask Gateway cluster.

  session  CPU used (mean since the last history row) and memory without file cache, from the pod's cgroup.
  Ray      running jobs from the Ray gateway; GPUs in use from the job log of MVA_training/VBF_run3/hpo_ray.py
           ("N running" during the HPO, folds left during the training; other jobs: unknown). Reserved cores/memory =
           GPUs x worker shape; used cores/memory/GPU from the <out-dir>/ray_usage/<pod>.json files the job writes.
  Dask     cores and memory of the connected workers, reserved and used (the scheduler's worker metrics).
Unknown values are null (a gap in the chart), never 0. History: one row per minute in <out>/usage.jsonl, kept
for 7 days; <out>/usage.json has the last 24 h for the page. Read-only for the jobs.

How to run: workflow/snakemake_status_page.py calls Usage(out_dir).update() in its loop. By hand (repo root):
    /work/pixi/global/.pixi/envs/default/bin/python workflow/af_usage.py [--out DIR] [--loop SEC]
Example (print one sample; writes only to the given directory):
    /work/pixi/global/.pixi/envs/default/bin/python workflow/af_usage.py --out /tmp/af_usage_test
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
RAY_GATEWAY = "http://ray-train-gateway:8265"
HISTORY_S, KEEP_S, PAGE_S, LOOKUP_S = 60, 7 * 86400, 86400, 60
GB = 1e9
KEYS = ("t", "gpu", "cpu_session", "cpu_ray", "cpu_dask", "mem_session", "mem_ray", "mem_dask",
        "cpu_ray_used", "mem_ray_used", "cpu_dask_used", "mem_dask_used", "gpu_load", "gpu_mem", "gpu_mem_total")
FRESH_S = 120  # a pod that reported longer ago is gone

HPO_RE = re.compile(r"\[driver\] hpo: (\d+)/(\d+) trials finished, (\d+) running")
TRAIN_RE = re.compile(r"\[driver\] train: (?:(\d+) folds in parallel|(\d+)/(\d+) folds done|all folds done)")


# --- session -------------------------------------------------------------------------
def cpu_seconds():
    try:
        return int((CGROUP / "cpu.stat").read_text().split()[1]) / 1e6
    except (OSError, ValueError, IndexError):
        return None


def session_memory():
    """GB in use without the reclaimable file cache (what Kubernetes counts)."""
    try:
        cache = re.search(r"^inactive_file (\d+)", (CGROUP / "memory.stat").read_text(), re.M)
        return (int((CGROUP / "memory.current").read_text()) - int(cache.group(1))) / GB
    except (OSError, ValueError, AttributeError):
        return None


# --- Ray -----------------------------------------------------------------------------
def _args(argv):
    return {a: b for a, b in zip(argv, argv[1:]) if a.startswith("--")}


def submitter_shape(out_dir):
    """--max-workers etc. of the live 'hpo_ray.py submit' for out_dir (the job itself does not record them)."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            argv = [a.decode(errors="replace") for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
            if "submit" not in argv or not any(a.endswith("hpo_ray.py") for a in argv):
                continue
            opt = _args(argv)
            if (Path(os.readlink(f"/proc/{pid}/cwd")) / opt.get("--out-dir", "")).resolve() == Path(out_dir).resolve():
                return opt
        except OSError:
            continue
    return {}


def gpus_from_log(text):
    """(GPUs in use, what the job is doing) from the tail of a hpo_ray.py job log; None before its first report."""
    gpus, stage = None, "starting"
    for ln in text.splitlines():
        if m := HPO_RE.search(ln):
            gpus, stage = int(m[3]), f"HPO, {m[1]} of {m[2]} trials"
        elif m := TRAIN_RE.search(ln):
            if m[1]:
                left = total = int(m[1])
            elif m[2]:
                left, total = int(m[3]) - int(m[2]), int(m[3])
            else:
                gpus, stage = 0, "training done"
                continue
            # one GPU per fold; folds still queued for a GPU show up in Ray's "cannot place" message below
            gpus, stage = left, f"training, {total - left} of {total} folds"
        elif stage.startswith("training,") and (m := re.search(r"'GPU': 1\.0\}\*(\d+)", ln)):
            gpus = max(left - int(m[1]), 0)
    return gpus, stage


def pod_reports(out_dir):
    """Latest ray_usage report of every pod of the job that is still alive."""
    out = []
    for p in (Path(out_dir) / "ray_usage").glob("*.json"):
        try:
            rec = json.loads(p.read_text())
            if time.time() - rec["t"] < FRESH_S:
                out.append(rec)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def ray_used(jobs):
    """Used cores, memory, GPU memory (sums) and GPU load (mean) of the running jobs. None unless every GPU in
    use has a report with that value: a partial sum next to the full reservation would look like idle workers."""
    if jobs is None:
        return {}
    pods, need = [p for j in jobs for p in j["pods"]], sum(j["gpus"] or 0 for j in jobs)
    out = {}
    for key, name in (("cpu", "cpu_ray_used"), ("mem", "mem_ray_used"), ("gpu_mem", "gpu_mem"),
                      ("gpu_mem_total", "gpu_mem_total"), ("gpu_load", "gpu_load")):
        v = [p[key] for p in pods if p.get(key) is not None]
        if not need:
            out[name] = None if key.startswith("gpu") or any(j["gpus"] is None for j in jobs) else 0
        elif len(v) >= need and all(j["gpus"] is not None for j in jobs):
            out[name] = sum(v) / (len(v) if key == "gpu_load" else 1)
    return out


def ray_jobs():
    """Running Ray jobs of the user, or None if the gateway cannot be read."""
    token = os.environ.get("RAY_AUTH_TOKEN")  # preset in every AF session
    req = urllib.request.Request(RAY_GATEWAY + "/api/jobs/", headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            jobs = json.load(r)
    except (OSError, ValueError):
        return None
    out = []
    for j in jobs:
        if j.get("status") not in ("RUNNING", "PENDING"):
            continue
        job = {"id": j.get("submission_id") or j.get("job_id"), "status": j["status"], "gpus": None, "stage": "", "asked": None,
               "cpus_each": None, "ram_each": None, "pods": []}
        try:
            opt = _args(shlex.split(j.get("entrypoint") or ""))
        except ValueError:
            opt = {}
        if j["status"] == "PENDING":
            job.update(gpus=0, stage="waiting for a GPU")
        elif d := opt.get("--out-dir"):
            shape = submitter_shape(d)
            job["pods"] = pod_reports(d)
            job["asked"] = int(shape["--max-workers"]) if "--max-workers" in shape else None
            job["cpus_each"] = float(opt.get("--cpus-per-worker") or 0) or None
            job["ram_each"] = float(shape.get("--ram-per-worker-gb") or 0) or None
            try:
                with open(Path(d) / f"ray_job_{job['id']}.log", "rb") as f:
                    f.seek(max(0, f.seek(0, 2) - 512 * 1024))
                    job["gpus"], job["stage"] = gpus_from_log(f.read().decode(errors="replace"))
            except OSError:
                pass
        out.append(job)
    return out


# --- Dask ----------------------------------------------------------------------------
_DASK = (  # subprocess with a timeout: a slow gateway must not stall the page loop
    "import json; from dask_gateway import Gateway\n"
    "n = c = m = uc = um = 0\n"
    "with Gateway() as g:\n"
    "    for r in g.list_clusters():\n"
    "        with g.connect(r.name, shutdown_on_close=False) as cl, cl.get_client() as k:\n"
    "            for w in k.scheduler_info(n_workers=-1)['workers'].values():\n"
    "                n += 1; c += w['nthreads']; m += w['memory_limit']\n"
    "                uc += w['metrics'].get('cpu', 0) / 100; um += w['metrics'].get('memory', 0)\n"
    "print(json.dumps({'workers': n, 'cpus': c, 'mem': m / 1e9, 'cpus_used': uc, 'mem_used': um / 1e9}))\n")


def dask_usage():
    try:
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", _DASK], capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


# --- history -------------------------------------------------------------------------
def _num(x):
    return None if x is None else round(x, 2)


def _reserved(jobs, key):
    """Sum over running jobs; None as soon as one job's use is unknown."""
    if jobs is None or any(j["gpus"] is None or (j["gpus"] and j[key] is None) for j in jobs):
        return None
    return sum(j["gpus"] * (j[key] or 0) for j in jobs)


class Usage:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.log = self.dir / "usage.jsonl"
        self.rows, self.cache = [], {}
        try:
            for ln in self.log.read_text().splitlines():
                try:
                    row = json.loads(ln)
                except ValueError:  # a line cut off by a kill
                    continue
                if row["t"] > time.time() - KEEP_S:
                    self.rows.append(row)
            self._write(self.log, "".join(json.dumps(r) + "\n" for r in self.rows))
        except OSError:
            pass
        self.last = self.tick = (time.time(), cpu_seconds())

    @staticmethod
    def _write(path, text):
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)

    def _cached(self, name, fn):
        t, v = self.cache.get(name, (0, None))
        if time.time() - t >= LOOKUP_S:
            v = fn()
            self.cache[name] = (time.time(), v)
        return v

    @staticmethod
    def _cores(a, b):
        return (b[1] - a[1]) / (b[0] - a[0]) if None not in (a[1], b[1]) and b[0] > a[0] else None

    def update(self):
        """Take one sample; add a history row once a minute. Returns the live numbers for status.json."""
        now = (time.time(), cpu_seconds())
        jobs, dask = self._cached("ray", ray_jobs), self._cached("dask", dask_usage)
        gpu = None if jobs is None or any(j["gpus"] is None for j in jobs) else sum(j["gpus"] for j in jobs)
        row = dict(zip(KEYS, (round(now[0]), gpu, self._cores(self.tick, now), _reserved(jobs, "cpus_each"),
                              dask and dask["cpus"], session_memory(), _reserved(jobs, "ram_each"), dask and dask["mem"])))
        row.update({k: None for k in KEYS if k not in row}, **ray_used(jobs),
                   cpu_dask_used=dask and dask["cpus_used"], mem_dask_used=dask and dask["mem_used"])
        row = {k: v if k == "t" else _num(v) for k, v in row.items()}
        self.tick = now
        if now[0] - self.last[0] >= HISTORY_S - 1:
            self.rows.append(dict(row, cpu_session=_num(self._cores(self.last, now))))
            self.last = now
            with open(self.log, "a") as f:
                f.write(json.dumps(self.rows[-1]) + "\n")
        self.rows = [r for r in self.rows if r["t"] > now[0] - KEEP_S]
        page = [[r.get(k) for k in KEYS] for r in self.rows if r["t"] > now[0] - PAGE_S]
        self._write(self.dir / "usage.json", json.dumps({"keys": KEYS, "rows": page}, separators=(",", ":")))
        limits = {"cpu": _num(float(os.environ.get("CPU_GUARANTEE") or 0) or None),
                  "mem": _num((float(os.environ.get("MEM_GUARANTEE") or 0) / GB) or None)}
        return {"now": row, "jobs": jobs, "dask": dask, "reserved": limits}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory of usage.jsonl / usage.json")
    ap.add_argument("--loop", type=float, default=0, help="sample every N seconds (0 = one sample)")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    u = Usage(args.out)
    while True:
        time.sleep(args.loop or 2)
        print(json.dumps(u.update(), indent=None if args.loop else 1), flush=True)
        if not args.loop:
            break


if __name__ == "__main__":
    main()
