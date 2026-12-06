"""Fill a drone map again, from the points it actually measured.

drone_fill writes its answer back over its input, so a map that has
already been filled cannot simply be filled again -- the second run would
treat the first run's invented points as things the drone saw. But nothing
is lost: point_source.u8 says which points were measured and which were
filled, so the measured ones can be lifted back out and the filling redone
from them with a different rule.

    python tools/refill.py --drone viewer/data/lc4_helped \\
        --truth viewer/data/102816036_truth
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main(args):
    drone = Path(args.drone)
    points = np.fromfile(drone / "points.f32", np.float32).reshape(-1, 3)
    colours = np.fromfile(drone / "colours.u8", np.uint8).reshape(-1, 3)
    source = np.fromfile(drone / "point_source.u8", np.uint8)

    mine = source == 1
    print(f"{len(points):,} points -> {int(mine.sum()):,} the drone measured")

    keep = drone.parent / f"{drone.name}_measured"
    keep.mkdir(exist_ok=True)

    for item in drone.iterdir():
        if item.is_file() and item.name not in {"points.f32", "colours.u8",
                                                "point_source.u8"}:
            shutil.copy2(item, keep / item.name)

    points[mine].astype(np.float32).tofile(keep / "points.f32")
    colours[mine].tofile(keep / "colours.u8")

    done = subprocess.run(
        [sys.executable, str(HERE / "drone_fill.py"),
         "--drone", str(keep), "--truth", args.truth],
        text=True)

    if done.returncode:
        raise SystemExit("drone_fill failed; the original is untouched")

    for name in ("points.f32", "colours.u8", "point_source.u8"):
        shutil.copy2(keep / name, drone / name)

    print(f"written back into {drone}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone", default="viewer/data/lc4_helped")
    parser.add_argument("--truth", default="viewer/data/102816036_truth")

    main(parser.parse_args())
