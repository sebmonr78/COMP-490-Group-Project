#!/bin/bash
# The House lab's flight and scan: ~/delta-speedtest/scan_house.sh's steps,
# for any saved version of a house and for one room as well as the whole.
#
#     HSSD_VERSION=VERSION ROOM=ROOM.json LAST=9 bash tools/lab_scan.sh SCENE NAME WEB
#
#   HSSD_VERSION  the house as saved in the lab's editor ("" = as HSSD made it)
#   ROOM          one room only: {name, loop: [[x, z], ...]} in Habitat's metres
#                 (tools/lab_jobs.py puts the clicked room there); the drone
#                 scans that room's stops and goes home to its dock
#   LAST          stop after this step (a room stops at 9: its scan and its
#                 sightings are spliced into the map it came from, lab_jobs.py)
#
# Steps (scan_house.sh's): 1 route, 2 fly, 3 depth, 4 export, 5 set, 6 train,
# 7 web, 8 greydep, 9 objects, 10 maps, 11 tidy. Progress: $LOG/step, $LOG/steps.csv.
set -uo pipefail
H=$1; NAME=$2; WEB=$3; FROM=${4:-1}
LAST=${LAST:-11}
ROOM=${ROOM:-}
# Wherever the repository is; the flights' working files in $RUNS
# (scan/where.py: $DELTA_RUNS, else ~/delta-speedtest).
SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(python3 "$SIM/scan/where.py")"          # SIM, RUNS, CONDA
SCAN=$SIM/scan
SD=$RUNS
SP=$SD/splat
RUN=$SD/$NAME
LOG=$SD/${NAME}_cost
DATA=$SP/data-$NAME
OUT=$SP/out-$NAME
ROUTE=$SIM/tests/scripts/lab_$NAME.json
PY=$CONDA/envs/habitat/bin/python
BPY=$CONDA/envs/brain/bin/python
SPY=$CONDA/envs/splat/bin/python
export HSSD_SCENE=$H HSSD_VERSION=${HSSD_VERSION:-}
if [ -e /dev/dxg ]; then export GALLIUM_DRIVER=d3d12 MESA_LOADER_DRIVER_OVERRIDE=d3d12; fi
mkdir -p "$LOG" "$SP"
[ "$FROM" = 1 ] && rm -f "$LOG"/steps.csv
echo idle > "$LOG"/step

step() {
    local n=$1 name=$2; shift 2
    [ "$n" -lt "$FROM" ] && return 0
    [ "$n" -gt "$LAST" ] && return 0
    echo "$name" > "$LOG"/step
    echo "=== $n $name $(date +%H:%M:%S)"
    local s; s=$(date +%s.%N)
    "$@" > "$LOG/$n-$name.log" 2>&1
    local rc=$?
    echo "$name,$s,$(date +%s.%N),$rc" >> "$LOG"/steps.csv
    echo idle > "$LOG"/step
    if [ $rc != 0 ]; then echo "$name FAILED (see $LOG/$n-$name.log)"; tail -5 "$LOG/$n-$name.log"; exit 1; fi
}

cd "$SIM"
step 1 route   $PY tools/scan_route.py --out "$ROUTE" ${ROOM:+--room "$ROOM"}
step 2 fly     env SCRIPT="$ROUTE" bash "$SCAN/fly.sh" "$NAME" --pose lidar --depth sgbm --record "$RUN/record"
step 3 depth   env VIEWS_TRUE=0 $PY "$SCAN/render_views.py" "$RUN"
cd "$SIM"
step 4 export  $BPY tools/export_map.py --map "$RUN/memory/$H/lidar" --name "$NAME"
cd "$SP"
step 5 set     $BPY "$SCAN/splat_data.py" "$RUN" "$DATA" 0 999999
step 6 train   $SPY "$SCAN/splat_train.py" "$DATA" "$OUT" --poses=brain --steps=7000 --refine=1 --depth=0.2 --duty=1.0
step 7 web     $SPY "$SCAN/splat_to_web.py" "$OUT" "raw-$NAME.splat" --min_opacity=0.1 --maxsize=0.3 \
                   --cameras="$DATA/cameras.npz" --near=4
step 8 greydep $SPY "$SCAN/splat_depths.py" "raw-$NAME.splat" "$DATA/cameras.npz" "depths-$NAME.npz"
cd /tmp
step 9 objects $BPY "$SIM/tools/scan_objects.py" --record "$RUN/record" --depths "$SP/depths-$NAME.npz" \
                   --cameras "$DATA/cameras.npz" --out "$SP/things-$NAME.npz"
cd "$SIM"
step 10 maps   $PY tools/scan_flat.py --splat "$SP/raw-$NAME.splat" --drone "viewer/data/$NAME" \
                   --web "web/data/$WEB" --depths "$SP/depths-$NAME.npz" \
                   --cameras "$DATA/cameras.npz" --things "$SP/things-$NAME.npz" --timing "$LOG/maps_timing.json"
step 11 tidy   rm -f "$DATA"/pictures_*.u8 "$DATA"/depths_*.f16
echo "=== done $(date +%H:%M:%S)"
