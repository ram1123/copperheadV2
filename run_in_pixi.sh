#!/usr/bin/env bash
set -euo pipefail

# Non-interactive sibling of enter_pixi.sh.
#
# enter_pixi.sh always ends with `exec bash`, so it's only useful from an
# interactive terminal - handed a command to run non-interactively (e.g. from
# an automated/background invocation), it just hangs waiting on stdin. This
# script does the same env setup (proxy reuse/creation, cmsset_default,
# PYTHONPATH) and then runs the given command, exiting with its status.
#
# Usage:
#   ./run_in_pixi.sh [--local|--cvmfs] <env> <command> [args...]
#
# Examples:
#   Defaults to the local project.
#   ./run_in_pixi.sh default python script.py
#   ./run_in_pixi.sh --local default python script.py
#   ./run_in_pixi.sh --cvmfs default python script.py
#   ./run_in_pixi.sh --cvmfs combine python script.py

WORKDIR="$(pwd)"
LOCAL_PIXI_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CVMFS_PIXI_PROJECT="/cvmfs/cms-af.opensciencegrid.org/paf/pixi/copperheadV2"

case "${1:-}" in
    --local)
        PIXI_PROJECT="$LOCAL_PIXI_PROJECT"
        shift
        ;;
    --cvmfs)
        PIXI_PROJECT="$CVMFS_PIXI_PROJECT"
        shift
        ;;
    *)
        PIXI_PROJECT="${PIXI_PROJECT:-$LOCAL_PIXI_PROJECT}"
        ;;
esac

PIXI_ENV="${1:-}"
shift || true

if [[ $# -eq 0 ]]; then
    echo "[ERROR] Usage: $0 [--local|--cvmfs] <env> <command> [args...]" >&2
    exit 1
fi

case "$PIXI_ENV" in
    combine|Combine) PIXI_ENV="combine" ;;
    default|Default) PIXI_ENV="default" ;;
    ci|CI) PIXI_ENV="ci" ;;
    *)
        echo "[ERROR] Unknown Pixi environment: $PIXI_ENV" >&2
        echo "Allowed: combine, default, ci" >&2
        exit 1
        ;;
esac

if [[ ! -d "$PIXI_PROJECT" ]]; then
    echo "[ERROR] Pixi project not found: $PIXI_PROJECT" >&2
    exit 1
fi

export WORKDIR

# GPU-less sessions lack the __cuda virtual package the cuda feature needs (docs/known_issues.md)
if ! command -v nvidia-smi >/dev/null 2>&1; then
    export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.4}"
fi

cd "$PIXI_PROJECT"
exec pixi run --as-is -e "$PIXI_ENV" bash -c '
set -euo pipefail
cd "$WORKDIR"

export X509_USER_PROXY="${WORKDIR}/voms_proxy.txt"
if [[ -f "$X509_USER_PROXY" ]] && voms-proxy-info -file "$X509_USER_PROXY" -exists -valid 12:00 >/dev/null 2>&1; then
    :
else
    echo "Setting up the proxy..." >&2
    voms-proxy-init -voms cms -rfc -valid 192:00 --out "$X509_USER_PROXY"
fi

export XRD_REQUESTTIMEOUT=300
if [[ -f /cvmfs/cms.cern.ch/cmsset_default.sh ]]; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh
fi
export PYTHONPATH="${WORKDIR}:${PYTHONPATH:-}"

exec "$@"
' bash "$@"
