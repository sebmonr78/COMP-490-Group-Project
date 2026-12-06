"""Put a drone's scan in the house's frame by the drone's own walls.

splat_align.py does this from the true camera poses. That is only a change
of coordinates, but it is one the drone could never make itself. This
makes it the way the drone's maps are now placed (drone_layout.py): the
walls the drone measured are laid onto the house's walls, and the scan
gets the very same turn and slide -- so the scan and the maps beside it
line up by the same rule, and no truth about where the cameras were is
used. The blobs keep their shape, size and places relative to each other.

    python tools/place_splat.py web/data/drone2.splat \\
        --drone viewer/data/house852_scan --truth viewer/data/102816852_truth

Overwrites the .splat in place.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drone_layout  # noqa: E402
import truth_help  # noqa: E402
from splat_align import BLOB, quaternion_of, spin  # noqa: E402


def main(args):
    drone = truth_help.load_drone(Path(args.drone))
    house = json.loads((Path(args.truth) / "map.json").read_text())
    bring, angle, _, _, _ = drone_layout.frame_onto(drone, house, print)

    # The turn and slide as a matrix, read off three points.
    origin, east, north = bring(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    turn = np.eye(3)
    turn[:2, 0], turn[:2, 1] = east - origin, north - origin
    shift = np.array([origin[0], origin[1], 0.0])

    blobs = np.fromfile(args.splat, dtype=BLOB)
    blobs["p"] = (blobs["p"].astype(np.float64) @ turn.T + shift).astype(np.float32)

    was_q = (blobs["r"].astype(np.float64) - 128) / 128
    length = np.linalg.norm(was_q, axis=1, keepdims=True)
    was_q /= np.where(length > 1e-6, length, 1.0)
    now_q = spin(quaternion_of(turn), was_q)
    blobs["r"] = np.clip(np.round(now_q * 128 + 128), 0, 255).astype(np.uint8)
    blobs.tofile(args.splat)

    print(f"{len(blobs):,} blobs turned {np.degrees(angle) % 360:.2f} deg and slid "
          f"{np.linalg.norm(shift):.2f} m onto the house, by the drone's own walls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splat")
    parser.add_argument("--drone", required=True)
    parser.add_argument("--truth", required=True)
    main(parser.parse_args())
