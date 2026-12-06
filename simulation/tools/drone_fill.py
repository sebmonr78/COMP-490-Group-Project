"""The drone's own cloud, tidied and its gaps closed -- with a little help.

The drone's cloud is messy for three reasons, and each gets its own answer:

    floaters    a quarter of its points land outside the house altogether:
                depth that went long through a doorway or a window. The plan
                says where the house is, so those go.
    fog         its depth spreads a surface over about 27 cm, so a wall
                reads as a cloud rather than a face. Points within a hand's
                width of a surface the plan knows are pulled onto it.
    holes       it never looked at some of what it drove past, so walls
                have gaps in them and floors have bald patches.

The holes are filled the way you would fill them yourself: from what is
next to them. A wall the drone saw the bottom of is a wall all the way up;
a bald patch of floor between two seen patches is floor. Filled points take
the colour of their neighbours and are marked as filled, so the map can
always say which parts it measured and which parts it reasoned.

    python tools/drone_fill.py --drone viewer/data/my_apartment_helped \\
        --truth viewer/data/102816036_truth

Writes points.f32, colours.u8 and source.u8 (1 measured, 2 filled) back
into the drone map, and says what it changed.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import map_forms  # noqa: E402
import procedural  # noqa: E402

CELL = 0.05               # metres: the grid everything is decided on
SNAP = 0.16               # a point this near a known surface is pulled onto it
FLAT = 0.12               # and this near the floor or a top counts as on it
THROUGH = 0.07            # this far inside a solid thing is a seen-through point
RISER = 0.08              # metres between the points a filled wall is made of
AROUND = 4                # cells: how far a filled spot looks for neighbours
STANDING = 0.35           # a wall is filled only up to what was seen, plus this
WENT_IN = 300             # points per m2: below this the drone only looked in


def grids(truth, low, shape):
    """The plan as pictures: floor, walls, furniture and their heights."""
    rooms = map_forms.indoor(truth)
    things = map_forms.things_in(truth, rooms)
    rows, cols = shape

    floor = np.zeros(shape, np.uint8)
    top = np.zeros(shape, np.float32)

    for room in rooms:
        loop = np.array(room["polygons"][0], float)
        spots = np.round((loop - low) / CELL).astype(np.int32)
        cv2.fillPoly(floor, [spots], 1)
        cv2.fillPoly(top, [spots], float(room.get("height") or 2.6))

    openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in truth.get("doors", [])]
    wall = np.zeros(shape, np.uint8)

    for run in procedural.wall_runs(rooms, openings):
        if run["base"] == 0.0:
            spots = np.round((np.array(procedural.corners_of(run)) - low) / CELL)
            cv2.fillPoly(wall, [spots.astype(np.int32)], 1)

    thing = np.zeros(shape, np.uint8)
    shelf = np.zeros(shape, np.float32)

    for item in things:
        spots = np.round((np.array(map_forms.box_corners(item)) - low) / CELL)
        cv2.fillPoly(thing, [spots.astype(np.int32)], 1)
        cv2.fillPoly(shelf, [spots.astype(np.int32)], float(item["size"][2]))

    return {"floor": floor > 0, "wall": wall > 0, "thing": thing > 0,
            "ceiling": top, "shelf": shelf, "rooms": rooms, "things": things}


def cells_of(points, low, shape):
    col = np.clip(((points[:, 0] - low[0]) / CELL).astype(np.int64), 0, shape[1] - 1)
    row = np.clip(((points[:, 1] - low[1]) / CELL).astype(np.int64), 0, shape[0] - 1)

    return row, col


def main(args):
    drone = Path(args.drone)
    truth = json.loads((Path(args.truth) / "map.json").read_text())
    procedural.measured_outside(truth)

    points = np.fromfile(drone / "points.f32", np.float32).reshape(-1, 3)
    colours = np.fromfile(drone / "colours.u8", np.uint8).reshape(-1, 3)

    rooms = map_forms.indoor(truth)
    edge = np.array([p for r in rooms for p in r["polygons"][0]], float)
    low, high = edge.min(axis=0) - 0.8, edge.max(axis=0) + 0.8
    shape = (int((high[1] - low[1]) / CELL) + 1, int((high[0] - low[0]) / CELL) + 1)

    plan = grids(truth, low, shape)
    solid = (plan["wall"] | plan["thing"]).astype(np.uint8)
    house = cv2.dilate((plan["floor"] | plan["wall"]).astype(np.uint8),
                       np.ones((5, 5), np.uint8)) > 0

    started = len(points)

    # ---- floaters: outside the house there is no house ---------------------
    row, col = cells_of(points, low, shape)
    inside = house[row, col] & (points[:, 2] > -0.25)
    inside &= points[:, 2] < plan["ceiling"][row, col] + 0.35
    points, colours = points[inside], colours[inside]
    floated = started - len(points)

    # ---- fog: a point near a surface belongs on it -------------------------
    row, col = cells_of(points, low, shape)
    z = points[:, 2]
    height = plan["ceiling"][row, col]
    shelf = plan["shelf"][row, col]

    on_floor = np.abs(z) < FLAT
    on_top = (shelf > 0.2) & (np.abs(z - shelf) < FLAT)
    on_lid = (height > 0) & (np.abs(z - height) < FLAT + 0.06)

    points[on_floor, 2] = 0.0
    points[on_top, 2] = shelf[on_top]
    points[on_lid, 2] = height[on_lid]
    flattened = int(on_floor.sum() + on_top.sum() + on_lid.sum())

    # Upright surfaces: the face of a wall or a piece of furniture. The
    # nearest face is found once for the whole picture, then every loose
    # point is slid onto the one nearest it.
    face = (cv2.dilate(solid, np.ones((3, 3), np.uint8)) - cv2.erode(
        solid, np.ones((3, 3), np.uint8))) > 0
    away, nearest = cv2.distanceTransformWithLabels(
        (~face).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    spot = np.zeros((nearest.max() + 1, 2), np.float32)
    ys, xs = np.nonzero(face)
    spot[nearest[ys, xs]] = np.stack([xs, ys], axis=1)

    loose = ~(on_floor | on_top | on_lid)
    pull = loose & (away[row, col] * CELL < SNAP)
    there = spot[nearest[row[pull], col[pull]]]
    points[pull, 0] = low[0] + (there[:, 0] + 0.5) * CELL
    points[pull, 1] = low[1] + (there[:, 1] + 0.5) * CELL
    pulled = int(pull.sum())

    # ---- seen through: deep inside something solid there is nothing to see --
    row, col = cells_of(points, low, shape)
    # Only walls are trusted for this: a wall is a wall all the way
    # through, while a furniture box is a box drawn round a shape, and the
    # real sofa inside it is mostly not a sofa.
    buried = cv2.distanceTransform(plan["wall"].astype(np.uint8),
                                   cv2.DIST_L2, 3) * CELL
    ghost = (buried[row, col] > THROUGH) & (points[:, 2] < plan["ceiling"][row, col])
    points, colours = points[~ghost], colours[~ghost]
    seen_through = int(ghost.sum())

    # ---- holes: fill them from what is beside them -------------------------
    row, col = cells_of(points, low, shape)
    has = np.zeros(shape, bool)
    has[row, col] = True

    tint = np.zeros(shape + (3,), np.float32)
    np.add.at(tint, (row, col), colours.astype(np.float32))
    count = np.zeros(shape, np.float32)
    np.add.at(count, (row, col), 1.0)
    tint[count > 0] /= count[count > 0, None]

    # What the drone was near enough to have seen: its own points say so.
    reached = cv2.dilate(has.astype(np.uint8),
                         np.ones((2 * AROUND + 1,) * 2, np.uint8)) > 0

    # ...and a room it only GLANCED into gets nothing at all. One stray
    # point through an open door was enough to let the filling build a
    # whole lavatory out of a single hit, which is the one thing the
    # drone's map must never do: it may close its own gaps, not invent
    # rooms it never entered. The cut-off is read off this house rather
    # than chosen -- every room the drone worked in holds 700 to 4,650 of
    # its own points per square metre, every room it merely looked into
    # holds under 135, and nothing at all sits in between.
    which = np.zeros(shape, np.int32)
    sizes = [0.0]

    for n, room in enumerate(plan["rooms"], start=1):
        loop = np.array(room["polygons"][0], float)
        cv2.fillPoly(which, [np.round((loop - low) / CELL).astype(np.int32)], int(n))
        sizes.append(0.5 * abs(np.dot(loop[:, 0], np.roll(loop[:, 1], 1))
                               - np.dot(loop[:, 1], np.roll(loop[:, 0], 1))))

    counted = np.bincount(which[row, col], minlength=len(sizes))

    for n, room in enumerate(plan["rooms"], start=1):
        rate = counted[n] / max(sizes[n], 0.5)

        if rate < WENT_IN:
            reached &= which != n
            print(f"  {room['name']} only glanced into ({rate:.0f} points/m2, "
                  f"{counted[n]:,} points): nothing filled there")

    # The colour to use where there is none: the average of what is beside it.
    spread = cv2.blur(tint, (2 * AROUND + 1,) * 2)
    weight = cv2.blur(count.clip(0, 1), (2 * AROUND + 1,) * 2)
    spread[weight > 0.01] /= weight[weight > 0.01, None]

    # How high the drone saw each stretch of wall, so a filled wall stops
    # where the real one does rather than running to the ceiling everywhere.
    reach = np.zeros(shape, np.float32)
    np.maximum.at(reach, (row, col), points[:, 2])
    tall = cv2.dilate(reach, np.ones((2 * AROUND + 1,) * 2, np.uint8))

    made, tints = [], []

    bald = plan["floor"] & ~plan["thing"] & reached & ~has
    ys, xs = np.nonzero(bald)
    made.append(np.stack([low[0] + (xs + 0.5) * CELL,
                          low[1] + (ys + 0.5) * CELL,
                          np.zeros(len(xs))], axis=1))
    tints.append(spread[ys, xs])
    floors_filled = len(xs)

    gap = face & reached & ~has
    ys, xs = np.nonzero(gap)
    columns, shades = [], []

    for y, x in zip(ys, xs):
        upto = min(float(tall[y, x]) + STANDING, float(plan["ceiling"][y, x]))

        if upto < RISER:
            continue

        steps = np.arange(0.0, upto, RISER)
        columns.append(np.stack([np.full(len(steps), low[0] + (x + 0.5) * CELL),
                                 np.full(len(steps), low[1] + (y + 0.5) * CELL),
                                 steps], axis=1))
        shades.append(np.repeat(spread[y, x][None], len(steps), axis=0))

    walls_filled = sum(len(c) for c in columns)

    if columns:
        made.append(np.concatenate(columns))
        tints.append(np.concatenate(shades))

    source = np.ones(len(points), np.uint8)
    extra = np.concatenate(made).astype(np.float32)
    extra_tint = np.clip(np.concatenate(tints), 0, 255).astype(np.uint8)

    points = np.concatenate([points, extra])
    colours = np.concatenate([colours, extra_tint])
    source = np.concatenate([source, np.full(len(extra), 2, np.uint8)])

    points.astype(np.float32).tofile(drone / "points.f32")
    colours.tofile(drone / "colours.u8")
    source.tofile(drone / "point_source.u8")

    kept = started - floated - seen_through
    print(f"{started:,} points from the drone")
    print(f"  {floated:,} floated outside the house        (dropped)")
    print(f"  {seen_through:,} sat inside something solid  (dropped)")
    print(f"  {flattened:,} snapped onto a floor, a top or a ceiling")
    print(f"  {pulled:,} slid onto the nearest upright face")
    print(f"  {floors_filled:,} bald floor cells filled from their neighbours")
    print(f"  {walls_filled:,} points added to walls it had only seen part of")
    print(f"{len(points):,} points now: {kept:,} measured, {len(extra):,} filled "
          f"({len(extra) / len(points) * 100:.0f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone", default="viewer/data/my_apartment_helped")
    parser.add_argument("--truth", default="viewer/data/102816036_truth")

    main(parser.parse_args())
