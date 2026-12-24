---
title: AF Status Pages
---

!!! info "Purdue AF only"
    These pages are served from inside your Purdue Analysis Facility session through the JupyterHub
    proxy, so the links only work from a browser logged into the AF hub.

## Snakemake status page

Every real `snakemake` run (not `-n` / `--summary`) starts a self-refreshing status page from the
Snakefile's `onstart:` and prints its link:

```
https://cms.geddes.rcac.purdue.edu/user/<your-user>/proxy/8765/snakemake/
```

Open it in a browser that is logged into the AF JupyterHub (the proxy uses the hub login). Top to bottom:

- **Headline**: "Running …", "Everything ran" or "Stopped before everything ran", with progress per pipeline step.
- **Needs attention**: only shown when there is a real problem (failed samples by error type, stalled log,
  lost cluster, expiring proxy). While a run is live, failures from earlier runs are "will be retried", not problems.
- **Stage-1 samples**: one row per year, one square per sample; hover a square for its events, time and tries,
  click a year for the table read from `<stage1_output>/<year>/_status/job_status.jsonl`.
- **Results** (significance, limits, scans, impacts), once the run has statistics jobs.
- **Details**, folded: run history (click a run to inspect it), jobs with log tails, step grids, DNN training,
  sample errors, settings and command.

The page re-reads its data every 15 s; the
generator stops itself after 2 h with no snakemake running. Disable it for one run with
`--config status_page=False`.

The headline, the problems and the sample rows merge **all runs with the same `run_tag`** as the selected run, so one place
answers "did everything run?": jobs done / expected per rule, stage-1 samples per year, a sample × year
grid. It says "everything ran" only when every expected job has its
`state/<run_tag>/*.done` marker and every non-skipped sample's last ledger record is `done`. Expected job
counts are the largest plan of any of the runs, because a resumed run plans only what is left. Years come
from the run's command line, which the generator records in `validation/job_status/snakemake/commands.json`
while the run is alive; for a run it never saw, they come from `workflow/config.yaml` and the card says so.

The link at the top right opens the dashboard of each running Dask Gateway cluster (looked up every 60 s).

Start it by hand (e.g. to look at finished runs, or after the pod restarted), from the repo root:

```bash
/work/pixi/global/.pixi/envs/default/bin/python workflow/snakemake_status_page.py --ensure
```

`--ensure` starts, each only if it is not already up, the page generator (detached job
`snakemake_status_page`) and the web server on port 8765 (detached job `status_page_server`, serving
`validation/job_status/`), then prints the link. The same server also serves the other status pages
under `validation/job_status/` (index at `.../proxy/8765/`). To start them separately:

```bash
PY=/work/pixi/global/.pixi/envs/default/bin/python
D=.claude/skills/run-copperheadV2-develop/detach_job.sh
MIN_PROXY_H=0 bash $D snakemake_status_page $PY workflow/snakemake_status_page.py --loop 15
MIN_PROXY_H=0 bash $D status_page_server $PY -m http.server 8765 --bind 127.0.0.1 --directory validation/job_status
# plans page (logs/plans/plans.yaml) -> .../proxy/8765/plans/
MIN_PROXY_H=0 bash $D status_page_plans $PY scripts/plans_status_page.py \
    --plans logs/plans/plans.yaml --out validation/job_status/plans --loop 60
```

The generator copies `workflow/snakemake_status_page.html` into the page dir only when it starts, so
after editing the page or the generator, restart it:
`kill -TERM -- -$(sed -n 2p logs/detached/snakemake_status_page.pid)`, then rerun `--ensure`.
A 502 / "connection refused" at the link means the server is down; `--ensure` brings it back.
