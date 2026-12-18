"""Stop furniture standing inside the walls.

Every flat map and every solid 3D form draws a piece of furniture as an
upright box: a centre, a size and an angle. The box comes from the span of
the real mesh, so a thing whose shape does not fill its box -- a corner
sofa, a television on a bracket, a door leaf -- ends up with corners that
reach past the thing itself, and those corners land in the wall behind it.
On the plan it reads as a cupboard buried in the brickwork.

Two ways to answer that. Cutting the box where the wall starts keeps the
position honest but turns a sofa into an odd polygon that no longer looks
like a sofa. Sliding the whole box into the room keeps the shape and moves
the position by a few centimetres. This takes the second: it is the smaller
lie, and it is the one a person looking at the plan would make themselves.

Anything that will not fit however far it is slid is left exactly where it
is and counted, because quietly deleting a thing from a map is worse than
drawing it badly.

    python tools/fit_things.py --map viewer/data/102816036_truth
    python tools/fit_things.py --map viewer/data/102816036_truth --apply
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import procedural  # noqa: E402

CELL = 0.02          # metres per pixel while testing a fit
EDGE = 0.6           # margin around the house, so nothing falls off the raster
TOLERANCE = 0.03     # share of a footprint allowed to sit in a wall
FURTHEST = 0.60      # metres: past this, sliding it is no longer the same thing
STEP = 0.02          # how finely to try
WAYS = 32            # directions to try sliding in

# A door leaf and a window belong in the wall: that is what they are for.
BELONGS = ("door", "window", "arch", "opening", "frame", "casing", "jamb")


def raster(rooms, doors):
    """Where a thing may stand: inside a room, clear of the walls."""
    corners = np.array([p for r in rooms for p in r["polygons"][0]], float)
    low = corners.min(axis=0) - EDGE
    high = corners.max(axis=0) + EDGE
    shape = (int((high[1] - low[1]) / CELL) + 1, int((high[0] - low[0]) / CELL) + 1)

    def cells(loop):
        spots = (np.array(loop, float) - low) / CELL

        return np.round(spots).astype(np.int32)

    open_floor = np.zeros(shape, np.uint8)

    for room in rooms:
        cv2.fillPoly(open_floor, [cells(room["polygons"][0])], 255)

    openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in doors]

    for wall in procedural.wall_runs(rooms, openings):
        cv2.fillPoly(open_floor, [cells(procedural.corners_of(wall))], 0)

    return open_floor, low


def footprint(thing, centre=None):
    """The thing's four corners, optionally from somewhere else."""
    size = list(thing["size"])
    size[0] = max(size[0], CELL * 2)          # a sliver still has to be drawn
    size[1] = max(size[1], CELL * 2)

    return procedural.corners(centre if centre is not None else thing["centre"],
                              size, math.radians(thing["angle"]))


def buried(open_floor, low, corners):
    """What share of this footprint is in a wall, or out of the house."""
    spots = np.round((np.array(corners, float) - low) / CELL).astype(np.int32)
    patch = np.zeros(open_floor.shape, np.uint8)
    cv2.fillConvexPoly(patch, spots, 255)

    whole = int((patch > 0).sum())

    if whole == 0:
        return 0.0

    return float(((patch > 0) & (open_floor == 0)).sum()) / whole


def slide(thing, open_floor, low):
    """The shortest nudge that puts this thing in the room. None if hopeless."""
    middle = np.array(thing["centre"], float)
    ways = [(math.cos(a), math.sin(a)) for a in
            np.linspace(0, 2 * math.pi, WAYS, endpoint=False)]

    far = STEP

    while far <= FURTHEST + 1e-9:
        best = None

        for dx, dy in ways:
            moved = middle + np.array([dx, dy]) * far
            share = buried(open_floor, low, footprint(thing, moved))

            if share <= TOLERANCE and (best is None or share < best[1]):
                best = (moved, share)

        if best is not None:
            return best[0], far

        far += STEP

    return None, None


def main(args):
    where = Path(args.map)
    path = where / "map.json"
    fields = json.loads(path.read_text())

    rooms = [r for r in fields["rooms"] if not r.get("outdoors")]
    open_floor, low = raster(rooms, fields.get("doors", []))

    names = {r["name"] for r in rooms}
    moved, stuck, fine, skipped = 0, 0, 0, 0
    shifts = []

    for thing in fields["objects"]:
        if thing.get("room") and thing["room"] not in names:
            continue

        word = (thing.get("category") or "").lower()

        if any(w in word for w in BELONGS):
            skipped += 1
            continue

        share = buried(open_floor, low, footprint(thing))

        if share <= TOLERANCE:
            fine += 1
            continue

        centre, far = slide(thing, open_floor, low)

        if centre is None:
            stuck += 1
            continue

        moved += 1
        shifts.append(far)

        if args.apply:
            thing["centre"] = [round(float(centre[0]), 3), round(float(centre[1]), 3)]
            thing["polygon"] = [[round(float(x), 3), round(float(y), 3)]
                               for x, y in procedural.footprint_of(thing)]

    total = fine + moved + stuck

    print(f"{where.name}: {total} things on the floor "
          f"(+{skipped} doors and windows, which belong in the wall)")
    print(f"  {fine} already clear of the walls")
    print(f"  {moved} reaching into a wall, slid out"
          + (f" by {np.mean(shifts)*100:.0f} cm on average, "
             f"{np.max(shifts)*100:.0f} cm at worst" if shifts else ""))
    print(f"  {stuck} that will not fit anywhere near -- left where they are")

    if args.apply:
        path.write_text(json.dumps(fields))
        print(f"\nwritten: {path}")
    else:
        print("\nnothing written; pass --apply to keep it")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--apply", action="store_true")
    main(parser.parse_args())
