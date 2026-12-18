"""The drone's map, drawn from what the DRONE measured, tidied by the plan.

truth_help.py "helps" by swapping: rooms take the plan's outlines, furniture
the plan's boxes, doors the plan's doors -- the drone only decides which of
them to keep. That draws a clean map, but it is the plan's map with the
drone's attendance on it, not the drone's map.

This builds every shape from the drone's own measurements, and lets the
plan TIDY a shape only where the drone's own measurement already shows it:

    walls      the drone's own fitted wall segments. Those that lie along
               a real wall (within SNAP_WALL of its face, same way) are laid
               onto its line and joined; if the drone measured COMPLETE or
               more of that wall, the whole wall is drawn -- the gaps are
               stretches it flew past without looking. A measured "wall"
               that is the face of real furniture (a shelf front), or
               stands where the house has no wall (PHANTOM_WALL), is not a
               wall. The rest stay as measured, if long enough.
    doors      the real doorways the drone flew through or measured open,
               in their real place and width. Its own "doors" -- where two
               of its rooms happen to touch -- are not used.
    furniture  the drone's own 3D points between the floor and the wall
               band, grouped into blobs. A blob that covers PIECE_SEEN of
               one or more real pieces becomes their neat rectangles (a
               blob over a table and chairs becomes the table and chairs);
               the rest of a blob stays as measured; a blob with nothing
               real under it is depth noise. Never-measured furniture is
               not drawn.
    height     each piece's height is the drone's own points over it.
    rooms      the drone's own floor, cut by the walls and doors above.
               Where it never measured the wall between two rooms, they
               stay one room. Floor it "saw" outside the house (through a
               window or a doorway, depth going long) is left out.
    occupancy  the drone's own free / solid / unknown grid; tiny gaps
               between free cells are closed and marked as filled.

The drone's map starts wherever it was switched on, so it is first turned
and slid onto the house by its own walls -- a change of coordinates, not a
correction. How good the result is gets measured by map_checks.py, which
the map never sees.

    python tools/drone_layout.py --drone viewer/data/house852_scan \\
        --truth viewer/data/102816852_truth \\
        --cloud viewer/data/house852_scan_helped \\
        --out viewer/data/house852_scan_own

--cloud is where the coloured points and the overhead photo are taken from.
"""


import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import procedural  # noqa: E402
import truth_help  # noqa: E402

CELL = truth_help.CELL         # 5 cm
SNAP_WALL = 0.15               # m: a measured wall this close to a real one is laid onto it
TURN_WALL = math.radians(8)    # and must run within this of the same way
SHORTEST = 0.6                 # m: an unmatched segment shorter than this is clutter, not wall
COMPLETE = 0.4                 # share of a real wall measured for the whole wall to be drawn
BRIDGE = 0.5                   # m: gaps this short between measured bits of one wall are closed
NEAR_THING = 0.15              # m: an unmatched "wall" this close to real furniture is its face
PHANTOM_WALL = 0.4             # m: an unmatched "wall" further than this from any real wall is noise
DOOR_PATH = 0.45               # m: flown this close to a real doorway -> it is a doorway
DOOR_FREE = 0.6                # or this share of the doorway measured as free floor
PIECE_SEEN = 0.5               # share of a real piece measured solid for it to be squared
LEFTOVER = 0.3                 # m2: what is left of a blob after squaring is kept if this big
PHANTOM_THING = 0.15           # a blob with less than this share on real furniture or walls is noise
ROOM_SMALLEST = 1.0            # m2: a walled-off pocket smaller than this joins its neighbour
WALL_FACE = 0.12               # m: points this far off a wall's face are on it
WALL_HIGH = 1.0                # m: points above this, by a wall, are the wall (furniture is lower)
HOUSE_EDGE = 0.3               # m: floor measured further out than this is outside the house
THINNEST_WALL = 0.10           # m: an unmatched wall is drawn this thick
SNAP_DOOR = 0.6                # m: a measured doorway this close to a real one takes its place
SQUARE_UP = 0.5                # overlap with a real piece for a blob to take its rectangle
SMALLEST = 0.06                # m2: a blob smaller than this is noise
CLEAR_OF_WALL = 0.10           # m: solid cells this close to a wall belong to the wall
CUT = 2.2                      # m: points above this are ceiling, not furniture
FLOOR_UP = 0.08                # m: points below this are floor or rug
WALL_BAND = (2.0, 2.5)         # m: points here, under the ceiling, mean wall or tall cupboard
NOT_FURNITURE = {"carpet", "rug", "skirting boards & trims", "curtain", "door", "window"}


def say_from(started):
    def say(line):
        print(f"  {line}   [{time.monotonic() - started:.0f}s]", flush=True)

    return say


def frame_onto(drone, house, say):
    """The drone's turn and slide onto the house, as truth_help works it out."""
    rooms = [r for r in house["rooms"] if not r.get("outdoors")]
    corners = np.array([p for room in rooms for p in room["polygons"][0]], float)
    low, high = corners.min(axis=0) - truth_help.EDGE, corners.max(axis=0) + truth_help.EDGE
    rough_shape = (int((high[1] - low[1]) / truth_help.COARSE),
                   int((high[0] - low[0]) / truth_help.COARSE))
    rough = np.zeros(rough_shape, np.float32)

    for room in rooms:
        rough[truth_help.stamp(room["polygons"][0], low, rough_shape, truth_help.COARSE)] = 1.0

    around = truth_help.turns_from_walls(drone["fields"], rooms)
    bring, fit, angle = truth_help.align(
        drone["free"], rough, low, truth_help.COARSE, say, around=around)
    walled = truth_help.align_on_walls(drone["fields"], rooms, low, high, say, around)

    if walled is not None:
        bring, angle = walled
    shape = (int((high[1] - low[1]) / CELL), int((high[0] - low[0]) / CELL))

    return bring, angle, low, shape, rooms


def to_cells(points, low, shape):
    return truth_help.rasterise(points, low, shape, CELL) > 0


def box_of(points):
    """The smallest turned rectangle round some floor points."""
    (cx, cy), (w, h), deg = cv2.minAreaRect(points.astype(np.float32))

    return [float(cx), float(cy)], [float(w), float(h)], float(deg)


def line_of(wall):
    """A real wall run as a centre, a direction and a half length."""
    a = wall["angle"]

    return np.array(wall["centre"], float), np.array([math.cos(a), math.sin(a)]), wall["size"][0] / 2




# ---------------------------------------------------------------------------
# Small raster helpers
# ---------------------------------------------------------------------------

def lookup(field, points, low):
    """The value of a raster under each point."""
    col = np.clip(((points[:, 0] - low[0]) / CELL).astype(np.int64), 0, field.shape[1] - 1)
    row = np.clip(((points[:, 1] - low[1]) / CELL).astype(np.int64), 0, field.shape[0] - 1)

    return field[row, col]


def metres_to(mask):
    """How far every cell is from the nearest cell of a mask, in metres."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * CELL


def boxes_mask(boxes, low, shape):
    mask = np.zeros(shape, bool)

    for box in boxes:
        mask |= truth_help.stamp(procedural.corners_of(box), low, shape, CELL).astype(bool)

    return mask


def along_line(p, q):
    """Points every cell along a segment."""
    count = max(2, int(np.linalg.norm(q - p) / CELL) + 1)

    return p + np.outer(np.linspace(0.0, 1.0, count), q - p)


# ---------------------------------------------------------------------------
# Walls
# ---------------------------------------------------------------------------

def real_walls_under(p, q, real_walls):
    """Every real wall piece a measured segment lies along, as (index, s0, s1).

    The drone measures a wall's FACE and the plan keeps its centre line, so
    the gap allowed is SNAP_WALL beyond the wall's half thickness. A segment
    that runs past a doorway lies along the pieces on both sides of it.
    """
    length = float(np.linalg.norm(q - p))
    way = (q - p) / length
    found = []

    for i, wall in enumerate(real_walls):
        centre, along, half = line_of(wall)
        turn = abs(math.atan2(way[0] * along[1] - way[1] * along[0], way @ along))
        turn = min(turn, math.pi - turn)

        if turn > TURN_WALL:
            continue

        across = np.array([-along[1], along[0]])
        off = max(abs((p - centre) @ across), abs((q - centre) @ across))
        s0, s1 = sorted([(p - centre) @ along, (q - centre) @ along])

        if off - wall["size"][1] / 2 > SNAP_WALL or s1 < -half or s0 > half:
            continue

        found.append((off, i, max(s0, -half), min(s1, half)))

    if not found:
        return []

    nearest = min(f[0] for f in found)

    return [(i, s0, s1) for off, i, s0, s1 in found if off <= nearest + 0.05]


def joined(spans, bridge):
    """Overlapping spans along one line made one, closing gaps up to bridge."""
    out = []

    for s0, s1 in sorted(spans):
        if out and s0 <= out[-1][1] + bridge:
            out[-1][1] = max(out[-1][1], s1)
        else:
            out.append([s0, s1])

    return out


def tidy_walls(segments, real_walls, wall_far, on_thing, high_far, low, ceiling):
    """The drone's wall segments, put straight and made whole where it earned it.

    Measured pieces of one real wall become one piece on its line, gaps under
    BRIDGE closed. A real wall the drone measured COMPLETE or more of is
    drawn whole -- the gaps were walls it flew past and did not look at.
    A measured "wall" that is really the face of a piece of furniture, or
    stands where the house has no wall at all, is not drawn as a wall.

    What the drone measured of a wall is its fitted segments AND its own
    depth points on the wall's face above WALL_HIGH (high_far: metres to the
    nearest cell where it has such points). The segment fitter keeps only
    long straight runs, so most of a wall the drone did see never becomes a
    segment; its points still show it.
    """
    spans, loose = {}, []
    count = {"measured": len(segments), "on_real_walls": 0, "as_measured": 0,
             "too_short": 0, "furniture_faces": 0, "phantom": 0,
             "real_walls_touched": 0, "real_walls_completed": 0}

    for p, q in segments:
        p, q = np.asarray(p, float), np.asarray(q, float)
        length = float(np.linalg.norm(q - p))

        if length < 0.25:
            count["too_short"] += 1
            continue

        under = real_walls_under(p, q, real_walls)

        if under:
            count["on_real_walls"] += 1

            for i, s0, s1 in under:
                spans.setdefault(i, []).append((s0, s1))
            continue

        if length < SHORTEST:
            count["too_short"] += 1
            continue

        loose.append((p, q, length))

    count["seen_by_points_only"] = 0

    for i, wall in enumerate(real_walls):
        centre, along, half = line_of(wall)
        at = np.arange(-half, half + 1e-9, CELL)
        line = centre + np.outer(at, along)
        on_face = lookup(high_far, line, low) <= wall["size"][1] / 2 + WALL_FACE
        runs, start = [], None

        for k, hit in enumerate(on_face):
            if hit and start is None:
                start = k
            if (not hit or k == len(at) - 1) and start is not None:
                end = k if hit else k - 1
                runs.append((at[start] - CELL / 2, at[end] + CELL / 2))
                start = None

        if runs:
            if i not in spans:
                count["seen_by_points_only"] += 1
            spans.setdefault(i, []).extend(runs)

    walls, seen_m, drawn_m = [], 0.0, 0.0

    for i, measured in spans.items():
        wall = real_walls[i]
        centre, along, half = line_of(wall)
        pieces = [s for s in joined(measured, BRIDGE) if s[1] - s[0] >= 0.3]

        if not pieces:
            continue
        seen = sum(s1 - s0 for s0, s1 in pieces)
        whole = seen >= COMPLETE * 2 * half
        count["real_walls_touched"] += 1
        seen_m += seen

        if whole:
            pieces = [[-half, half]]
            count["real_walls_completed"] += 1

        for s0, s1 in pieces:
            if s1 - s0 < 0.05:
                continue

            middle = centre + along * (s0 + s1) / 2
            drawn_m += s1 - s0
            walls.append({"centre": [float(middle[0]), float(middle[1])],
                          "size": [float(s1 - s0), float(wall["size"][1]), ceiling],
                          "angle": float(wall["angle"]), "base": 0.0,
                          "snapped": True, "completed": bool(whole)})

    for p, q, length in loose:
        line = along_line(p, q)

        if on_thing(line).mean() >= 0.5:
            count["furniture_faces"] += 1
            continue

        if float(np.median(lookup(wall_far, line, low))) > PHANTOM_WALL:
            count["phantom"] += 1
            continue

        way, middle = (q - p) / length, (p + q) / 2
        walls.append({"centre": [float(middle[0]), float(middle[1])],
                      "size": [length, THINNEST_WALL, ceiling],
                      "angle": float(math.atan2(way[1], way[0])), "base": 0.0,
                      "snapped": False, "completed": False})
        count["as_measured"] += 1

    count["measured_m_on_real"] = round(seen_m, 1)
    count["drawn_m_on_real"] = round(drawn_m, 1)

    return walls, count


def cut_doors(walls, doors):
    """Take each doorway out of the wall it sits in."""
    out = []

    for wall in walls:
        pieces = [wall]

        for door in doors:
            next_pieces = []

            for piece in pieces:
                centre, along, half = line_of(piece)
                rel = np.array(door["xy"], float) - centre
                across = abs(rel @ np.array([-along[1], along[0]]))
                at = rel @ along
                gap = door["width"] / 2

                if across > max(piece["size"][1], 0.25) or abs(at) > half + gap:
                    next_pieces.append(piece)
                    continue

                for s0, s1 in ((-half, at - gap), (at + gap, half)):
                    if s1 - s0 < 0.05:
                        continue

                    middle = centre + along * (s0 + s1) / 2
                    next_pieces.append(dict(piece, centre=[float(middle[0]), float(middle[1])],
                                            size=[float(s1 - s0)] + list(piece["size"][1:])))

            pieces = next_pieces

        out += pieces

    return out


# ---------------------------------------------------------------------------
# Doors
# ---------------------------------------------------------------------------

def confirmed_doors(real_doors, real_walls, path, free, low):
    """The real doorways the drone has evidence for, in their real place and size.

    Evidence is the drone's own: it flew through (its path passes within
    DOOR_PATH), or it measured the doorway as open floor (DOOR_FREE of the
    cells across it free). A doorway it has no evidence for is not drawn.
    """
    doors, how = [], {"flown_through": 0, "seen_open": 0, "no_evidence": 0}
    rows, cols = np.mgrid[-10:11, -10:11]

    for door in real_doors:
        xy = np.array(door["xy"], float)
        evidence = None

        if len(path) and float(np.min(np.hypot(*(path - xy).T))) <= DOOR_PATH:
            evidence = "flown_through"
        else:
            reach = min(door["width"] / 2, 0.5) / CELL
            disc = np.hypot(rows, cols) <= reach
            cells = xy + np.stack([cols[disc], rows[disc]], axis=1) * CELL

            if lookup(free, cells, low).mean() >= DOOR_FREE:
                evidence = "seen_open"

        if evidence is None:
            how["no_evidence"] += 1
            continue

        how[evidence] += 1
        nearest, along = None, np.array([1.0, 0.0])

        for wall in real_walls:
            centre, way, half = line_of(wall)
            at = np.clip((xy - centre) @ way, -half, half)
            gap = float(np.linalg.norm(xy - (centre + way * at)))

            if nearest is None or gap < nearest:
                nearest, along = gap, way

        doors.append({"xy": [float(xy[0]), float(xy[1])], "width": float(door["width"]),
                      "along": [float(along[0]), float(along[1])],
                      "tidied": True, "evidence": evidence})

    return doors, how


# ---------------------------------------------------------------------------
# Furniture
# ---------------------------------------------------------------------------

def measured_things(points, wall_mask, inside, low, shape, real_things, near_real):
    """Furniture from the drone's own 3D points.

    Its flat solid layer cannot be used for this: it marks anything solid at
    any height, so furniture and the wall behind it run into one region the
    size of a room. The points can tell them apart: a wall was measured
    reaching up towards the ceiling (WALL_BAND); furniture stands lower, and
    a rug or the floor lower still (above FLOOR_UP only).

    A real piece whose footprint the drone's own points cover PIECE_SEEN or
    more of (points standing above the floor, below the wall band) is drawn
    as that piece's neat rectangle -- that also splits one blob over a table
    and its chairs back into a table and chairs. What is left of the blobs
    stays as measured. A blob with almost nothing real under it
    (PHANTOM_THING) is depth noise and is not drawn.
    """
    col = ((points[:, 0] - low[0]) / CELL).astype(np.int64)
    row = ((points[:, 1] - low[1]) / CELL).astype(np.int64)
    on = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    col, row, z = col[on], row[on], points[on, 2]

    low_band = (z > FLOOR_UP) & (z < WALL_BAND[0])
    high_band = (z >= WALL_BAND[0]) & (z <= WALL_BAND[1])

    stood = np.zeros(shape, np.int32)
    np.add.at(stood, (row[low_band], col[low_band]), 1)
    reached = np.zeros(shape, np.int32)
    np.add.at(reached, (row[high_band], col[high_band]), 1)
    top = np.zeros(shape, np.float32)
    np.maximum.at(top, (row[low_band], col[low_band]), z[low_band].astype(np.float32))

    tall = cv2.dilate((reached >= 3).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    cells = (stood >= 3) & ~tall & ~wall_mask & inside
    cells = cv2.morphologyEx(cells.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cells = cv2.morphologyEx(cells, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cells.astype(np.uint8),
                                                               connectivity=8)

    real = []

    for thing in real_things:
        if thing.get("base", 0.0) > 0.3 or thing["category"] in NOT_FURNITURE:
            continue

        foot = truth_help.stamp(procedural.footprint_of(thing), low, shape, CELL).astype(bool)

        if foot.sum():
            rows, cols = np.nonzero(foot)
            real.append((thing, foot, (rows.min(), rows.max(), cols.min(), cols.max())))

    def as_measured(part):
        rows, cols = np.nonzero(part)
        floor = np.stack([low[0] + (cols + 0.5) * CELL, low[1] + (rows + 0.5) * CELL], axis=1)
        centre, size, deg = box_of(floor)

        return {"category": "furniture", "centre": centre,
                "size": [max(size[0], CELL), max(size[1], CELL),
                         float(np.percentile(top[part], 90))],
                "angle": deg, "base": 0.0, "squared_by_plan": False}

    things = []
    tally = {"blobs": 0, "squared": 0, "as_measured": 0, "phantom": 0}
    measured = (stood >= 2) & inside
    squared_feet = np.zeros(shape, bool)

    for thing, foot, _ in real:
        own = foot & ~wall_mask

        if own.sum() == 0 or (measured & own).sum() < PIECE_SEEN * own.sum():
            continue

        here = foot & measured
        things.append({"category": thing["category"], "centre": thing["centre"],
                       "size": [thing["size"][0], thing["size"][1],
                                float(np.percentile(top[here], 90))],
                       "angle": thing["angle"], "base": 0.0, "squared_by_plan": True})
        squared_feet |= foot
        tally["squared"] += 1

    cells &= ~cv2.dilate(squared_feet.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cells.astype(np.uint8),
                                                               connectivity=8)

    for label in range(1, count):
        x, y, w, h, area = stats[label]

        if area * CELL * CELL < SMALLEST:
            continue

        tally["blobs"] += 1
        blob = labels == label

        if area * CELL * CELL < LEFTOVER and (blob & near_real).sum() < blob.sum():
            continue

        if (blob & near_real).sum() < PHANTOM_THING * blob.sum():
            tally["phantom"] += 1
            continue

        things.append(as_measured(blob))
        tally["as_measured"] += 1

    return things, tally


# ---------------------------------------------------------------------------
# Rooms
# ---------------------------------------------------------------------------

def walled_rooms(floor, walls, doors, low, shape, ceiling):
    """The drone's floor, cut into rooms by the walls and doorways it measured.

    Rooms are what its walls close off. Where it never measured the wall
    between two rooms, they stay one room: nothing it did not see is used
    to split them.
    """
    barrier = boxes_mask(walls, low, shape)

    for door in doors:
        along = np.array(door["along"])
        barrier |= boxes_mask([{"centre": door["xy"], "size": [door["width"] + 0.2, 0.1, 0],
                                "angle": float(math.atan2(along[1], along[0]))}], low, shape)

    open_floor = floor & ~barrier
    count, labels = cv2.connectedComponents(open_floor.astype(np.uint8), connectivity=4)
    areas = np.bincount(labels.ravel(), minlength=count) * CELL * CELL
    keep = sorted((l for l in range(1, count) if areas[l] >= ROOM_SMALLEST),
                  key=lambda l: -areas[l])
    renumber = np.zeros(count, np.int32)
    renumber[keep] = np.arange(1, len(keep) + 1)
    rooms_at = renumber[labels]

    # The wall cells and the small pockets go to the room beside them.
    for _ in range(80):
        empty = (rooms_at == 0) & floor

        if not empty.any():
            break

        grown = cv2.dilate(rooms_at.astype(np.float32), np.ones((3, 3), np.uint8))
        take = empty & (grown > 0)

        if not take.any():
            break

        rooms_at[take] = grown[take].astype(np.int32)

    rooms = []

    for number in range(1, len(keep) + 1):
        mask = (rooms_at == number).astype(np.uint8)
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not found:
            continue

        outline = cv2.approxPolyDP(max(found, key=cv2.contourArea), 1.5, True)[:, 0, :]

        if len(outline) < 3:
            continue

        loop = np.stack([low[0] + (outline[:, 0] + 0.5) * CELL,
                         low[1] + (outline[:, 1] + 0.5) * CELL], axis=1)
        centre, size, deg = box_of(loop)
        rows, cols = np.nonzero(mask)

        rooms.append({
            "id": number, "name": f"Room {number}", "label": None, "named_by": "drone",
            "outdoors": False,
            "polygons": [[[round(float(x), 3), round(float(y), 3)] for x, y in loop]],
            "centre": [float(low[0] + (np.median(cols) + 0.5) * CELL),
                       float(low[1] + (np.median(rows) + 0.5) * CELL)],
            "area": round(float(mask.sum() * CELL * CELL), 2),
            "length": round(max(size), 2), "width": round(min(size), 2),
            "perimeter": round(float(cv2.arcLength(loop.astype(np.float32), True)), 2),
            "height": ceiling, "angle": deg,
        })

    return rooms


# ---------------------------------------------------------------------------

def main(args):
    say = say_from(time.monotonic())
    drone = truth_help.load_drone(Path(args.drone))
    house = json.loads((Path(args.truth) / "map.json").read_text())
    fields = drone["fields"]
    ceiling = float(fields.get("ceiling_height") or 2.6)

    print(f"{fields['name']}, drawn from its own measurements")
    bring, angle, low, shape, real_rooms = frame_onto(drone, house, say)

    free = to_cells(bring(drone["free"]), low, shape)
    solid = to_cells(bring(drone["solid"]), low, shape)
    points = bring(drone["points"])
    path = bring(np.asarray(drone["path"], float)[:, :2])

    # What the plan knows, as rasters, for the tidying rules to ask.
    real_openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in house.get("doors", [])]
    real_walls = [w for w in procedural.wall_runs(real_rooms, real_openings) if w["base"] == 0.0]
    real_wall_mask = boxes_mask(real_walls, low, shape)
    thing_mask = np.zeros(shape, bool)

    for thing in house.get("objects", []):
        if thing["category"] not in NOT_FURNITURE:
            thing_mask |= truth_help.stamp(procedural.footprint_of(thing), low, shape,
                                           CELL).astype(bool)

    wall_far = metres_to(real_wall_mask)
    high = np.zeros(shape, np.int32)
    tall_points = points[(points[:, 2] >= WALL_HIGH) & (points[:, 2] <= ceiling - 0.15)]
    col = ((tall_points[:, 0] - low[0]) / CELL).astype(np.int64)
    row = ((tall_points[:, 1] - low[1]) / CELL).astype(np.int64)
    on = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    np.add.at(high, (row[on], col[on]), 1)
    high_far = metres_to(high >= 2)
    thing_near = metres_to(thing_mask) <= NEAR_THING
    house_mask = np.zeros(shape, bool)

    for room in real_rooms:
        house_mask |= truth_help.stamp(room["polygons"][0], low, shape, CELL).astype(bool)

    # Doors: the real doorways the drone flew through or saw open.
    doors, how = confirmed_doors(house.get("doors", []), real_walls, path, free, low)
    own = [bring(np.array([d["xy"]], float))[0] for d in fields.get("doors", [])]
    agree = sum(any(np.hypot(*(xy - np.array(d["xy"]))) <= SNAP_DOOR for d in doors) for xy in own)
    say(f"doors        {len(doors)} of {len(house.get('doors', []))} real doorways confirmed "
        f"({how['flown_through']} flown through, {how['seen_open']} seen open); "
        f"{agree} of its own {len(own)} 'doors' agree, the rest were rooms touching")

    # Walls: its own segments, straightened, merged and completed.
    segments = [bring(np.array(s, float)) for s in fields["walls"]["segments"]]
    walls, count = tidy_walls(segments, real_walls, wall_far,
                              lambda line: lookup(thing_near, line, low), high_far, low, ceiling)
    walls = cut_doors(walls, doors)
    real_m = sum(w["size"][0] for w in real_walls)
    say(f"walls        {count['measured']} measured segments: {count['on_real_walls']} on real "
        f"walls, {count['as_measured']} kept as measured, {count['furniture_faces']} were "
        f"furniture faces, {count['phantom']} phantom, {count['too_short']} too short; "
        f"{count['seen_by_points_only']} more real walls seen only in its depth points")
    say(f"             {count['measured_m_on_real']:.0f} m measured along "
        f"{count['real_walls_touched']} real walls -> {count['drawn_m_on_real']:.0f} m drawn "
        f"({count['real_walls_completed']} completed) of {real_m:.0f} m in the house")

    wall_mask = np.zeros(shape, bool)

    for wall in walls:
        grown = dict(wall, size=[wall["size"][0], wall["size"][1] + 2 * CLEAR_OF_WALL, 0])
        wall_mask |= truth_help.stamp(procedural.corners_of(grown), low, shape, CELL).astype(bool)

    # Furniture: its own blobs, squared or split where they cover real pieces.
    inside = cv2.dilate((free | solid).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    near_real = cv2.dilate((thing_mask | real_wall_mask).astype(np.uint8),
                           np.ones((9, 9), np.uint8)).astype(bool)
    things, tally = measured_things(points, wall_mask, inside, low, shape,
                                    house.get("objects", []), near_real)
    in_house = cv2.dilate(house_mask.astype(np.uint8), np.ones((1 + 2 * round(HOUSE_EDGE / CELL),) * 2,
                                                               np.uint8)).astype(bool)
    indoors = [t for t in things if lookup(in_house, np.array([t["centre"]], float), low)[0]]
    tally["outside_house"] = len(things) - len(indoors)
    things = indoors
    say(f"furniture    {tally['squared']} real pieces its points cover, squared; "
        f"{tally['blobs']} other blobs -> {tally['as_measured']} kept as measured, "
        f"{tally['phantom']} phantom; {tally['outside_house']} outside the house left out")

    # Rooms: its own floor, closed off by the walls and doors it measured.
    floor = free.copy()

    for cells in drone["mine"].values():
        floor |= to_cells(bring(cells), low, shape)

    floor = cv2.morphologyEx(floor.astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((5, 5), np.uint8)).astype(bool)
    outside_m2 = float((floor & ~in_house).sum() * CELL * CELL)
    floor &= in_house
    rooms = walled_rooms(floor, walls, doors, low, shape, ceiling)
    say(f"rooms        {len(rooms)} closed off by its walls: "
        + ", ".join(f"{r['area']:.0f}" for r in rooms[:12]) + (" ..." if len(rooms) > 12 else "")
        + f" m2  ({outside_m2:.0f} m2 'floor' seen outside the house left out)")

    # Occupancy: its own grid, tiny gaps closed.
    state = np.zeros(shape, np.uint8)
    state[free] = 1
    state[solid] = 2
    around = cv2.filter2D(free.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                          borderType=cv2.BORDER_CONSTANT)
    gap = (state == 0) & (around >= 5)
    state[gap] = 1
    source = np.zeros(shape, np.uint8)
    source[free | solid] = 1
    source[gap] = 2
    say(f"occupancy    {free.sum() * CELL * CELL:.0f} m2 free and "
        f"{solid.sum() * CELL * CELL:.0f} m2 solid as measured, "
        f"{gap.sum() * CELL * CELL:.1f} m2 of gaps closed")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    layout = {
        "name": f"{fields['name']} (its own)",
        "scene": fields.get("scene"),
        "helped": True,
        "grid": {"rows": shape[0], "cols": shape[1], "resolution": CELL,
                 "origin": [round(float(low[0]), 3), round(float(low[1]), 3)],
                 "codes": {"unknown": 0, "free": 1, "solid": 2}},
        "walls": {"outlines": [], "segments": [], "metres": 0.0},
        "wall_boxes": walls,
        "rooms": rooms,
        "objects": things,
        "doors": [{k: v for k, v in d.items() if k != "along"} for d in doors],
        "path": [[round(float(x), 3), round(float(y), 3)] for x, y in path],
        "points": {"count": len(drone["points"])},
        "ceiling_height": ceiling,
        "help": {
            "turned_degrees": round(math.degrees(angle) % 360, 2),
            "walls": count,
            "furniture": tally,
            "doors": dict(how, confirmed=len(doors), own_agreeing=agree, own=len(own)),
            "outside_floor_left_out_m2": round(outside_m2, 1),
            "gaps_closed_m2": round(float(gap.sum() * CELL * CELL), 1),
            "filled_m2": round(float(gap.sum() * CELL * CELL), 1),
        },
        "stats": {"rooms": len(rooms), "objects": len(things),
                  "floor_m2": round(sum(r["area"] for r in rooms), 1)},
        "missing": [],
    }

    (out / "map.json").write_text(json.dumps(layout, indent=1))
    (out / "rolling.u8").write_bytes(state.tobytes())
    (out / "solid.u8").write_bytes(np.where(state == 2, 2, 0).astype(np.uint8).tobytes())
    (out / "source.u8").write_bytes(source.tobytes())

    cloud = Path(args.cloud)

    for name in ("points.f32", "colours.u8", "flags.u8", "point_source.u8",
                 "topdown.png", "topdown.json"):
        if (cloud / name).exists():
            shutil.copy(cloud / name, out / name)

    say(f"written      {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone", required=True, help="the drone's own export")
    parser.add_argument("--truth", required=True, help="the house's plan, for tidying")
    parser.add_argument("--cloud", required=True, help="where the coloured points and photo are")
    parser.add_argument("--out", required=True)
    main(parser.parse_args())
