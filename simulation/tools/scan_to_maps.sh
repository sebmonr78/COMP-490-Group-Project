#!/bin/bash
# From a trained scan to every map in the viewer -- one command, no hand work.
#
# The drone flies (run_drone.sh --record), its scan is trained on its own
# pictures and poses (~/delta-speedtest/splat: render_views -> splat_data ->
# splat_train --poses=brain), and then:
#
#   splat_to_web.py  the trained scan -> a .splat file
#   splat_depths.py  depth pictures of the Scan view's own blobs, from where the drone's camera stood
#                    (its own poses), for the grey 3D
#   scan_flat.py     places it from the scan alone (dock at the origin, turned
#                    so the scan's own walls run along the page) and reads every flat
#                    map straight off its blobs: photo, floor plan, occupancy,
#                    height, semantic. No house plan, no simulated scene,
#                    nothing drawn in; and the grey 3D, those depth pictures
#                    fused into one surface in one colour.
#
#   bash tools/scan_to_maps.sh SPLAT_RUN CAMERAS_DIR DRONE_EXPORT RECORD NAME WEB
#   bash tools/scan_to_maps.sh out-house2-drone data-house2-drone \
#        house852_scan ~/delta-speedtest/house852_scan/record house2_scan drone2
set -e
RUN=$1; CAMS=$2; DRONE=$3; RECORD=$4; NAME=$5; WEB=$6
SIM=~/COMP-490-Group-Project/simulation
SP=~/delta-speedtest/splat
PY=~/miniconda3/envs/habitat/bin/python
SPY=~/miniconda3/envs/splat/bin/python

(cd $SP && $SPY splat_to_web.py $RUN raw-$NAME.splat --min_opacity=0.1 --maxsize=0.3 \
     --cameras=$CAMS/cameras.npz --near=4 && $SPY splat_depths.py raw-$NAME.splat $CAMS/cameras.npz depths-$NAME.npz)
cd $SIM
$PY tools/scan_flat.py --splat $SP/raw-$NAME.splat --drone viewer/data/$DRONE \
    --record $RECORD --web web/data/$WEB --depths $SP/depths-$NAME.npz --cameras $CAMS/cameras.npz
