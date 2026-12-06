"""The overhead photo, made from the scan instead of from a render.

The top-down photo every flat map lies on top of has until now been one
orthographic camera placed above the house by the simulator -- a RENDER of
the house, not a measurement of it. On a house plan that is fair enough,
since the plan is the simulator's own truth anyway. But it means the
picture owes nothing to the flight, and a map that owes nothing to the
flight cannot say anything about the flight.

This builds the same picture out of the survey flight's own coloured
depth: every pixel is the colour of the highest thing the flight actually
measured there, below the ceiling cut. Where the flight never looked there
is nothing to draw, and that is the point -- the holes are the honest part.

Small holes are closed from their neighbours, out to a hand's width and no
further, because a 3 cm cloud drawn at 1.5 cm a pixel is speckled even
where it is complete. Anything further than that stays black.

    python tools/scan_maps.py --scan ~/delta-speedtest/splat/scan-house-full \\
        --map viewer/data/102816036_truth

Writes topdown.png and topdown.json into the map folder, keeping whatever
render was there as topdown_render.png.
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

REACH = 0.08              # metres: how far a hole may be filled from its edge
UNDER = 0.15              # keep points this far below the ceiling cut


def photo(xyz, rgb, origin, step, size, cut):
    """Straight down: the colour of the highest thing measured in each cell."""
    wide, tall = size

    col = np.floor((xyz[:, 0] - origin[0]) / step).astype(np.int64)
    row = tall - 1 - np.floor((xyz[:, 1] - origin[1]) / step).astype(np.int64)

    keep = ((col >= 0) & (col < wide) & (row >= 0) & (row < tall)
            & (xyz[:, 2] <= cut))

    col, row = col[keep], row[keep]
    high = xyz[keep, 2]
    tint = rgb[keep]

    # Painting in order of height makes the last write the highest one,
    # which is what looking down at a house means.
    order = np.argsort(high, kind="stable")

    picture = np.zeros((tall, wide, 3), np.uint8)
    drawn = np.zeros((tall, wide), np.uint8)

    picture[row[order], col[order]] = tint[order]
    drawn[row[order], col[order]] = 255

    return picture, drawn


def close_holes(picture, drawn, step):
    """Fill a gap from its nearest measured pixel, but only a short way."""
    far, nearest = cv2.distanceTransformWithLabels(
        255 - drawn, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)

    rows, cols = np.nonzero(drawn)
    order = nearest[rows, cols]
    source = np.zeros(order.max() + 1, np.int64)
    source[order] = rows * picture.shape[1] + cols

    close = (far * step <= REACH) & (drawn == 0)
    flat = source[nearest[close]]

    filled = picture.copy()
    filled[close] = picture.reshape(-1, 3)[flat]

    return filled, close


def main(args):
    where = Path(args.map).expanduser()

    if args.scan:
        cloud = np.load(Path(args.scan).expanduser() / "points_true.npz")
        xyz, rgb = cloud["xyz"].astype(np.float64), cloud["rgb"]
    else:
        # The drone's own cloud, in the house frame -- truth_help turned and
        # slid it there, which is a change of coordinates and not a
        # correction: no point moved relative to any other.
        from_map = Path(args.drone).expanduser()
        xyz = np.frombuffer((from_map / "points.f32").read_bytes(),
                            np.float32).reshape(-1, 3).astype(np.float64)
        rgb = np.frombuffer((from_map / "colours.u8").read_bytes(),
                            np.uint8).reshape(-1, 3)

    placing = where / "topdown.json"
    fields = json.loads((where / "map.json").read_text())

    # A drone map has no picture of its own to take a frame from, so it
    # borrows the house's -- the same origin and the same scale, so its
    # photo lies exactly on top of the house's and the two can be compared
    # pixel for pixel. Borrowing the FRAME is not borrowing the picture.
    framed = Path(args.frame).expanduser() / "topdown.json" if args.frame else placing

    if framed.exists():
        told = json.loads(framed.read_text())
        origin = np.array(told["origin"], float)
        step = float(told["metres_per_pixel"])
        size = told["size"]
        cut = float(told.get("cut_height", 2.2))
    else:
        rooms = [r for r in fields["rooms"] if not r.get("outdoors")]
        corners = np.array([p for r in rooms for p in r["polygons"][0]], float)
        low, high = corners.min(axis=0) - 0.4, corners.max(axis=0) + 0.4
        step = 0.015
        origin = low
        size = [int((high[0] - low[0]) / step), int((high[1] - low[1]) / step)]
        cut = float(fields.get("ceiling_height") or 2.6) - 0.4

    picture, drawn = photo(xyz, rgb, origin, step, size, cut - UNDER)
    filled, closed = close_holes(picture, drawn, step)

    cells = drawn.size
    print(f"{fields['name']} from {len(xyz):,} measured points")
    print(f"  {drawn.astype(bool).sum() / cells * 100:5.1f}% of the picture measured")
    print(f"  {closed.sum() / cells * 100:5.1f}% closed from neighbours "
          f"(within {REACH * 100:.0f} cm)")
    print(f"  {(1 - (drawn.astype(bool) | closed).sum() / cells) * 100:5.1f}% "
          f"left black -- never looked at")

    render = where / "topdown_render.png"

    if (where / "topdown.png").exists() and not render.exists():
        shutil.copy(where / "topdown.png", render)
        print(f"  kept the old render as {render.name}")

    cv2.imwrite(str(where / "topdown.png"), filled[:, :, ::-1])
    placing.write_text(json.dumps({
        "origin": [round(float(origin[0]), 3), round(float(origin[1]), 3)],
        "metres_per_pixel": step,
        "size": [int(size[0]), int(size[1])],
        "cut_height": cut,
        "from": "the survey flight's own coloured depth",
        "up": "+y of the map is up the picture",
    }, indent=1))

    print(f"written: {where / 'topdown.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", help="a survey flight folder (points_true.npz)")
    parser.add_argument("--drone", help="a drone map folder (points.f32 + colours.u8)")
    parser.add_argument("--map", required=True, help="the map folder to write into")
    parser.add_argument("--frame", help="take the picture's frame from this map")
    told = parser.parse_args()

    if not told.scan and not told.drone:
        parser.error("give either --scan or --drone")

    main(told)
