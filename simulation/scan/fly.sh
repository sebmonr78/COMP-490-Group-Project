#!/bin/bash
# One scripted DELTA flight for a scan, with the window showing.
#
#     SCRIPT=ROUTE.json bash scan/fly.sh NAME [extra run_drone.sh args...]
#
# Writes $RUNS/NAME/ (scan/where.py: $DELTA_RUNS, else ~/delta-speedtest):
# the window's log (sim.log), the brain's log, the pose trace, and the map the
# brain built (memory/). Your own saved maps in outputs/memory are moved
# aside first and put back after, untouched (a scan flies with --fresh).
set -uo pipefail

SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(python3 "${SIM}/scan/where.py")"          # SIM, RUNS, CONDA

# What an interactive terminal gets from ~/.bashrc, which a script does not:
# conda, and (in WSL) Habitat drawing on the GPU instead of the CPU.
source "${CONDA}/etc/profile.d/conda.sh"
if [ -e /dev/dxg ]; then
    export GALLIUM_DRIVER=d3d12 MESA_LOADER_DRIVER_OVERRIDE=d3d12
fi

NAME="${1:?name}"; shift
OUT="${RUNS}/${NAME}"
SCRIPT="${SCRIPT:?SCRIPT=route.json}"

if pgrep -f "python -u -m delta.brain|python demo/run_drone.py" > /dev/null; then
    echo "DELTA is already running -- close it first." >&2
    exit 1
fi

ASIDE="${RUNS}/memory-aside-$(date +%Y%m%d-%H%M%S)"
mkdir -p "${RUNS}"
if [ -d "${SIM}/outputs/memory" ]; then
    mv "${SIM}/outputs/memory" "${ASIDE}"
    echo "your maps: moved aside to ${ASIDE}"
fi

rm -rf "${OUT}"
mkdir -p "${OUT}"
cd "${SIM}"
rm -rf outputs/eval/live_map
rm -f outputs/eval/live_map.jsonl

bash run_drone.sh --fresh --profile "$@" --script "${SCRIPT}" \
    --trace "${OUT}/trace.jsonl" > "${OUT}/sim.log" 2>&1
RC=$?

cp outputs/logs/brain.log "${OUT}/brain.log" 2>/dev/null
[ -d outputs/memory ] && mv outputs/memory "${OUT}/memory"

if [ -d "${ASIDE}" ]; then
    mv "${ASIDE}" "${SIM}/outputs/memory"
    echo "your maps: put back in outputs/memory"
fi

if [ "${RC}" != 0 ]; then
    echo "the window ended with ${RC}; the end of its log:" >&2
    tail -20 "${OUT}/sim.log" >&2
    # A flight that recorded pictures (stopped early, cancelled) is still
    # one to make a map from; one that never flew is an error.
    if ! ls "${OUT}/record/frames/"*.npz > /dev/null 2>&1; then
        exit "${RC}"
    fi
fi
exit 0
