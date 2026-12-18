"""One map layer from the drone's scan -- and every map drawn from it.

The scan (the Gaussian splat trained on the drone's own pictures and depth,
with the drone's own camera positions) is the one source. Its blobs carry
where each bit of the house is, how high, and what colour. Everything else
is the scan made into objects:

    walls      tall, straight things: cells where the scan stands above
               WALL_HIGH, in runs at least STRAIGHT long, straightened to the
               scan's own main wall direction. Gaps under BRIDGE closed. A
               tall straight thing thicker than THICKEST_WALL is furniture.
    doorways   gaps of DOOR width in one wall line that the drone flew
               through, or that the scan shows as open floor.
    furniture  the scan's blobs standing between the floor and FURNITURE_TOP,
               away from walls, grouped; each its own box, squared to the
               walls if within SNAP_TURN of them; as high as the scan is.
    floor      where the scan has floor; small holes closed.
    rooms      that floor, cut by those walls and doorways. A piece is a ROOM
               only if walls, doorways or tall things close ENCLOSED (75 %)
               of its edge; a less closed piece is open floor, not named.
               Walls are read between WALL_HIGH and DOOR_HEAD, so the wall
               over a doorway does not close the doorway.
    colours    every block -- wall, floor, furniture -- takes the colour most
               of the scan's blobs inside it share (map_forms.Cloud).

So the grey and simplified 3D, floor plan, occupancy, height and semantic
maps and the overhead photo all come from the same blobs the Scan view
shows, on the same sheet, and agree with it and with each other.

No house plan is used. The simulated scene -- the building's shell as the
simulator renders it -- only CONFIRMS and fixes a little:

    * a straight tall run with no wall in the scene under it (SCENE_NEAR) is
      not a wall; it was solid, so it is kept as furniture
    * a confirmed wall may slide up to NUDGE onto the scene's wall line
    * a doorway is kept only if the scene has no wall across it
    * blobs beyond the building's floor (depth out of a window) are dropped

Everything is placed by where the drone was switched on (its start spot and
heading), what a real drone knows about its dock -- the scan included.

    python tools/scan_layout.py --splat ~/delta-speedtest/splat/raw-house1.splat \\
        --drone viewer/data/lc4_route --record ~/delta-speedtest/lc4-old_route/record \\
        --scene ~/habitat-data/versioned_data/hssd-hab/stages/102816036.glb \\
        --out viewer/data/lc4_scan --web-splat web/data/drone.splat
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

import procedural  # noqa: E402
from splat_align import BLOB, quaternion_of, spin  # noqa: E402

CELL = 0.05             # m: one cell of the layer
SOLID = 128             # blob opacity (of 255) for it to count as a surface
FINEST = 0.10           # m: blobs bigger than this are haze, not surface
FLOOR_UP = 0.08         # m: blobs below this are floor
WALL_HIGH = 1.0         # m: blobs above this stand like a wall (furniture is lower)
DOOR_HEAD = 1.9         # m: and below this -- above it a doorway has wall over it
ENCLOSED = 0.75         # share of its edge walls or tall things must close for a room
SPREAD = 6              # samples a scan blob is spread into, over its own size
FURNITURE_TOP = 2.0     # m: furniture blobs are below this
STRAIGHT = 0.6          # m: a tall run this long and straight is a wall
BRIDGE = 0.5            # m: gaps in a wall line shorter than this are closed
THICKEST_WALL = 0.40    # m: a tall straight thing thicker than this is furniture
WALL_THICK = (0.08, 0.25)
SNAP_TURN = 12.0        # deg: furniture this close to square with the walls is squared
DOOR = (0.6, 2.6)       # m: a gap this wide in one wall line may be a doorway
SAME_LINE = 0.15        # m: wall pieces this close across are one wall line
SCENE_NEAR = 0.15       # m: a scene wall this close confirms a measured wall
NUDGE = 0.10            # m: the scene may slide a wall this far, no further
SMALLEST_THING = 0.08   # m2
FEWEST_BLOBS = 8
ROOM_SMALLEST = 1.0     # m2
EDGE = 0.5              # m of paper round the map
LEGEND = 2.4            # m of paper on the right for the maps' keys
SCENE_SAMPLES = 2_000_000


def say_from(started):
    return lambda line: print(f"  {line}   [{time.monotonic() - started:.0f}s]", flush=True)


def turn(points, angle):
    """Points turned by -angle (into a frame whose x runs along angle)."""
    c, s = math.cos(angle), math.sin(angle)

    return np.asarray(points, float)[..., :2] @ np.array([[c, -s], [s, c]])


def unturn(points, angle):
    return turn(points, -angle)


class Grid:
    """A sheet of cells in metres."""

    def __init__(self, low, high):
        self.low = np.array(low, float)
        self.shape = (int(math.ceil((high[1] - low[1]) / CELL)),
                      int(math.ceil((high[0] - low[0]) / CELL)))

    def index(self, xy):
        col = np.floor((xy[:, 0] - self.low[0]) / CELL).astype(np.int64)
        row = np.floor((xy[:, 1] - self.low[1]) / CELL).astype(np.int64)
        good = (col >= 0) & (col < self.shape[1]) & (row >= 0) & (row < self.shape[0])

        return row, col, good

    def count(self, xy):
        out = np.zeros(self.shape, np.int32)
        row, col, good = self.index(xy)
        np.add.at(out, (row[good], col[good]), 1)

        return out

    def top(self, xyz):
        out = np.zeros(self.shape, np.float32)
        row, col, good = self.index(xyz)
        np.maximum.at(out, (row[good], col[good]), xyz[good, 2].astype(np.float32))

        return out

    def at(self, field, xy):
        row, col, _ = self.index(xy)

        return field[np.clip(row, 0, self.shape[0] - 1), np.clip(col, 0, self.shape[1] - 1)]

    def stamp(self, loop):
        mask = np.zeros(self.shape, np.uint8)
        cells = np.round((np.asarray(loop, float) - self.low) / CELL - 0.5).astype(np.int32)
        cv2.fillPoly(mask, [cells], 1)

        return mask.astype(bool)

    def world(self, mask):
        row, col = np.nonzero(mask)

        return np.stack([self.low[0] + (col + 0.5) * CELL, self.low[1] + (row + 0.5) * CELL], 1)


def kernel(n):
    return np.ones((n, n), np.uint8)


# ---------------------------------------------------------------------------
# Placing it, and the scene to confirm against
# ---------------------------------------------------------------------------

def start_spot(record):
    """Where the drone was switched on: the one thing everything is placed by."""
    first = json.loads(open(Path(record).expanduser() / "truth.jsonl").readline())
    start = np.array([first["lens"][0], -first["lens"][2]])
    angle = math.radians(90.0 + first["heading"])     # its forward is the house's +y

    return (lambda xy: unturn(xy, angle) + start), angle, start


def scene_points(glb):
    import trimesh

    mesh = trimesh.load(Path(glb).expanduser(), force="mesh")
    xyz, _ = trimesh.sample.sample_surface(mesh, SCENE_SAMPLES)

    return np.c_[xyz[:, 0], -xyz[:, 2], xyz[:, 1]]


def floor_level(z):
    """The scan's floor height: the most common height near zero."""
    hist, edges = np.histogram(z, bins=60, range=(-0.3, 0.3))

    return float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2)


def place_web_splat(source, target, angle, start, floor):
    """The Scan view's own file, placed exactly as the layer is."""
    blobs = np.fromfile(Path(source).expanduser(), dtype=BLOB)
    p = blobs["p"].astype(np.float64)
    blobs["p"] = np.c_[unturn(p, angle) + start, p[:, 2] - floor].astype(np.float32)
    rotation = np.eye(3)
    rotation[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    q = (blobs["r"].astype(np.float64) - 128) / 128
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)
    blobs["r"] = np.clip(np.round(spin(quaternion_of(rotation), q) * 128 + 128), 0, 255).astype(np.uint8)
    blobs.tofile(Path(target).expanduser())

    return len(blobs)


# ---------------------------------------------------------------------------
# Walls: tall straight things
# ---------------------------------------------------------------------------

def wall_direction(tall):
    """The scan's own main wall direction, from its straight tall runs."""
    lines = cv2.HoughLinesP(tall.astype(np.uint8) * 255, 1, np.pi / 720, 30,
                            minLineLength=int(STRAIGHT / CELL) * 2, maxLineGap=3)

    if lines is None:
        return 0.0

    x0, y0, x1, y1 = lines[:, 0, :].T.astype(float)
    angle = np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 90
    length = np.hypot(x1 - x0, y1 - y0)
    votes, edges = np.histogram(angle, bins=180, range=(0, 90), weights=length)
    peak = (edges[np.argmax(votes)] + edges[np.argmax(votes) + 1]) / 2
    spread = ((angle - peak + 45) % 90) - 45
    near = np.abs(spread) <= 1.0

    return math.radians(peak + float(np.average(spread[near], weights=length[near])))


def straight_runs(tall, grid, vertical):
    """Long straight runs of tall cells along one axis of the turned grid."""
    mask = tall.T if vertical else tall
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                              np.ones((1, int(STRAIGHT / CELL)), np.uint8))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE,
                              np.ones((1, int(BRIDGE / CELL) + 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    along0, across0 = (grid.low[1], grid.low[0]) if vertical else (grid.low[0], grid.low[1])
    runs = []

    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        piece = (labels[y:y + h, x:x + w] == i) & (mask[y:y + h, x:x + w] > 0)
        profile = piece.sum(axis=1).astype(float)

        if profile.sum() == 0:
            continue

        centre = y + float((np.arange(h) * profile).sum() / profile.sum())
        runs.append({"a0": along0 + x * CELL, "a1": along0 + (x + w) * CELL,
                     "c": across0 + (centre + 0.5) * CELL,
                     "thick": float((profile >= 0.5 * profile.max()).sum() * CELL),
                     "c0": across0 + y * CELL, "c1": across0 + (y + h) * CELL,
                     "vertical": vertical})

    return runs


def run_line(run, along):
    if run["vertical"]:
        return np.stack([np.full_like(along, run["c"]), along], 1)

    return np.stack([along, np.full_like(along, run["c"])], 1)


def box_of_run(run, way, height, thick):
    mid = (run["a0"] + run["a1"]) / 2
    centre = np.array([run["c"], mid]) if run["vertical"] else np.array([mid, run["c"]])

    return {"centre": [float(v) for v in unturn(centre[None], way)[0]],
            "size": [float(run["a1"] - run["a0"]), float(thick), float(height)],
            "angle": float(way + (math.pi / 2 if run["vertical"] else 0.0)), "base": 0.0}


def confirm_runs(runs, scene_tall_turned):
    """Ask the scene whether each run stands on a wall; slide it on a little."""
    tree = cKDTree(scene_tall_turned)
    kept, not_walls, nudged = [], [], 0

    for run in runs:
        line = run_line(run, np.arange(run["a0"] + CELL / 2, run["a1"], CELL))
        reach = min(run["thick"], WALL_THICK[1]) / 2 + SCENE_NEAR

        if np.mean([len(h) > 0 for h in tree.query_ball_point(line, reach)]) < 0.5:
            not_walls.append(run)
            continue

        index = sorted({i for found in tree.query_ball_point(line, 0.3) for i in found})
        across = scene_tall_turned[index, 0 if run["vertical"] else 1]
        shift = float(np.clip(np.median(across) - run["c"], -NUDGE, NUDGE))
        nudged += abs(shift) >= 0.01
        kept.append(dict(run, c=run["c"] + shift, slid=shift))

    return kept, not_walls, nudged


def wall_gaps(walls):
    """Openings of doorway width: between two pieces of one wall line, and
    between a wall's end and the wall it runs towards at a right angle."""
    gaps = []

    for vertical in (False, True):
        lines = sorted((w for w in walls if w["vertical"] == vertical), key=lambda w: w["c"])
        across = [w for w in walls if w["vertical"] != vertical]
        groups = []

        for w in lines:
            if groups and abs(w["c"] - groups[-1][-1]["c"]) <= SAME_LINE:
                groups[-1].append(w)
            else:
                groups.append([w])

        for group in groups:
            group.sort(key=lambda w: w["a0"])
            c = float(np.mean([w["c"] for w in group]))
            reach = group[0]["a1"]

            for there in group[1:]:
                gaps.append((vertical, c, reach, there["a0"]))
                reach = max(reach, there["a1"])

            # From each end of the line to the first wall across its way.
            ends = [(group[0]["a0"], -1), (max(w["a1"] for w in group), +1)]

            for end, way in ends:
                facing = [w["c"] - way * w["thick"] / 2 for w in across
                          if w["a0"] - SAME_LINE <= c <= w["a1"] + SAME_LINE
                          and (w["c"] - end) * way > 0]

                if facing:
                    face = min(facing, key=lambda f: abs(f - end))
                    gaps.append((vertical, c, min(end, face), max(end, face)))

    return [g for g in gaps if DOOR[0] <= g[3] - g[2] <= DOOR[1]]


def doorways(walls, path_t, floor_t, grid_t, scene_tall_t):
    """Wall openings that the drone flew through or saw open."""
    tree = cKDTree(scene_tall_t)
    doors, how = [], {"flown_through": 0, "seen_open": 0, "closed_in_scene": 0}

    for vertical, c, a0, a1 in wall_gaps(walls):
        if any(d["vertical"] == vertical and abs(d["c"] - c) <= SAME_LINE
               and abs((d["a0"] + d["a1"]) / 2 - (a0 + a1) / 2) < 0.3 for d in doors):
            continue

        k = 0 if vertical else 1                      # the across axis
        side = path_t[:, k] - c
        crossed = np.sign(side[:-1]) != np.sign(side[1:])
        at = (path_t[:-1, 1 - k] + path_t[1:, 1 - k]) / 2
        along = np.arange(a0 + CELL / 2, a1, CELL)
        evidence = None

        if np.any(crossed & (at > a0) & (at < a1)):
            evidence = "flown_through"
        elif all(grid_t.at(floor_t, run_line({"vertical": vertical, "c": c + d}, along)).mean()
                 >= 0.6 for d in (-0.3, 0.0, 0.3)):
            evidence = "seen_open"

        if evidence is None:
            continue

        middle = run_line({"vertical": vertical, "c": c}, np.arange(a0 + 0.1, a1 - 0.1, CELL))

        if len(middle) and np.mean([len(h) > 0 for h in
                                    tree.query_ball_point(middle, 0.1)]) > 0.3:
            how["closed_in_scene"] += 1
            continue

        how[evidence] += 1
        doors.append({"a0": a0, "a1": a1, "c": c, "vertical": vertical,
                      "evidence": evidence})

    return doors, how


# ---------------------------------------------------------------------------
# Furniture and rooms
# ---------------------------------------------------------------------------

def own_box(cells_xy, way):
    """A blob's smallest box -- squared to the walls if it nearly is.
    Returns centre, size, angle in DEGREES (as map_forms reads furniture)."""
    turned = turn(cells_xy, way)
    _, _, deg = cv2.minAreaRect(turned.astype(np.float32))
    off = deg % 90
    off = min(off, 90 - off)

    if off <= SNAP_TURN:
        lo = turned.min(axis=0) - CELL / 2
        hi = turned.max(axis=0) + CELL / 2
        centre = unturn(((lo + hi) / 2)[None], way)[0]

        return centre.tolist(), (hi - lo).tolist(), math.degrees(way), True

    (cx, cy), (w, h), deg = cv2.minAreaRect(cells_xy.astype(np.float32))

    return [float(cx), float(cy)], [float(w), float(h)], float(deg), False


def rooms_from(floor, walls, doors, tall, grid, ceiling):
    """The floor cut by walls and doorways. A piece is a ROOM only if walls,
    doorways or tall things close ENCLOSED of its edge; otherwise it is open
    floor, drawn but not named."""
    barrier = np.zeros(grid.shape, bool)

    for box in walls:
        barrier |= grid.stamp(procedural.corners_of(box))

    for door in doors:
        barrier |= grid.stamp(procedural.corners_of(
            {"centre": door["xy"], "size": [door["width"] + 0.2, 0.1, 0], "angle": door["angle"]}))

    count, labels = cv2.connectedComponents((floor & ~barrier).astype(np.uint8), connectivity=4)
    areas = np.bincount(labels.ravel(), minlength=count) * CELL * CELL
    closing = cv2.dilate((barrier | tall).astype(np.uint8), kernel(3)).astype(bool)
    enclosed = {}

    for l in range(1, count):
        if areas[l] < ROOM_SMALLEST:
            continue

        piece = labels == l
        edge = cv2.dilate(piece.astype(np.uint8), kernel(3)).astype(bool) & ~piece
        enclosed[l] = float((edge & closing).sum() / max(edge.sum(), 1))

    keep = sorted(enclosed, key=lambda l: (enclosed[l] < ENCLOSED, -areas[l]))
    renumber = np.zeros(count, np.int32)
    renumber[keep] = np.arange(1, len(keep) + 1)
    rooms_at = renumber[labels]

    for _ in range(80):
        take = (rooms_at == 0) & floor
        grown = cv2.dilate(rooms_at.astype(np.float32), kernel(3))
        take &= grown > 0

        if not take.any():
            break

        rooms_at[take] = grown[take].astype(np.int32)

    rooms, named = [], 0

    for number in range(1, len(keep) + 1):
        closed = enclosed[keep[number - 1]]
        is_room = closed >= ENCLOSED
        named += is_room
        mask = (rooms_at == number).astype(np.uint8)
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not found:
            continue

        outline = cv2.approxPolyDP(max(found, key=cv2.contourArea), 1.5, True)[:, 0, :]

        if len(outline) < 3:
            continue

        loop = grid.low + (outline + 0.5) * CELL
        _, (w, h), deg = cv2.minAreaRect(loop.astype(np.float32))
        middle = np.median(grid.world(mask.astype(bool)), axis=0)
        rooms.append({
            "id": number, "name": f"Room {named}" if is_room else "", "label": None,
            "named_by": "drone", "outdoors": False, "is_room": bool(is_room),
            "enclosed": round(closed, 2),
            "polygons": [[[round(float(x), 3), round(float(y), 3)] for x, y in loop]],
            "centre": [float(middle[0]), float(middle[1])],
            "area": round(float(mask.sum() * CELL * CELL), 2),
            "length": round(float(max(w, h)), 2), "width": round(float(min(w, h)), 2),
            "perimeter": round(float(cv2.arcLength(loop.astype(np.float32), True)), 2),
            "height": ceiling, "angle": float(deg),
        })

    return rooms


# ---------------------------------------------------------------------------

def main(args):
    say = say_from(time.monotonic())
    fields = json.loads((Path(args.drone) / "map.json").read_text())
    ceiling = float(fields.get("ceiling_height") or 2.6)
    print(f"{fields['name']}: one layer from its scan")

    blobs = np.fromfile(Path(args.splat).expanduser(), dtype=BLOB)
    surface = (blobs["c"][:, 3] >= SOLID) & (blobs["s"].max(axis=1) <= FINEST)
    xyz = blobs["p"][surface].astype(np.float64)
    rgb = blobs["c"][surface, :3]
    sizes = blobs["s"][surface].astype(np.float64)
    floor = floor_level(xyz[:, 2])
    bring, angle, start = start_spot(args.record)
    xyz = np.c_[bring(xyz), xyz[:, 2] - floor]
    path = bring(np.array(fields["path"], float)[:, :2])
    say(f"scan         {len(blobs):,} blobs, {len(xyz):,} solid surface blobs; floor at "
        f"{floor * 100:+.0f} cm; placed by its start spot, turned {math.degrees(angle):.1f} deg")

    if args.web_splat:
        count = place_web_splat(args.splat, args.web_splat, angle, start, floor)
        say(f"scan view    {count:,} blobs placed the same way -> {args.web_splat}")

    # The scene confirms: blobs beyond the building's floor go.
    scene = scene_points(args.scene)
    scene_floor = scene[scene[:, 2] < 0.1, :2]
    rough = Grid(scene_floor.min(0) - 1, scene_floor.max(0) + 1)
    building = cv2.dilate((rough.count(scene_floor) > 0).astype(np.uint8), kernel(13)).astype(bool)
    inside = (xyz[:, 2] > -0.1) & (xyz[:, 2] < ceiling + 0.15)

    if not args.no_scene:
        inside &= rough.at(building, xyz)

    say(f"scene check  {(~inside).sum():,} blobs beyond the building's floor or under it dropped")
    xyz, rgb = xyz[inside], rgb[inside]

    # One sheet for every map, with room on the right for the keys.
    low = xyz[:, :2].min(0) - EDGE
    high = xyz[:, :2].max(0) + EDGE
    paper_high = high + np.array([LEGEND, 0.0])
    grid = Grid(low, paper_high)
    floor_xy = xyz[xyz[:, 2] < FLOOR_UP, :2]
    high_band = (xyz[:, 2] >= WALL_HIGH) & (xyz[:, 2] <= DOOR_HEAD)
    tall = grid.count(xyz[high_band, :2]) >= 1
    tall = cv2.morphologyEx(tall.astype(np.uint8), cv2.MORPH_CLOSE, kernel(3)).astype(bool)

    # Walls, on a grid turned square to the scan's own walls.
    way = wall_direction(tall)
    turned = turn(xyz, way)
    tgrid = Grid(turned.min(0) - EDGE, turned.max(0) + EDGE)
    tall_t = cv2.morphologyEx((tgrid.count(turned[high_band]) >= 1).astype(np.uint8),
                              cv2.MORPH_CLOSE, kernel(3)).astype(bool)
    runs = straight_runs(tall_t, tgrid, False) + straight_runs(tall_t, tgrid, True)
    thin = [r for r in runs if r["thick"] <= THICKEST_WALL]
    thick = [r for r in runs if r["thick"] > THICKEST_WALL]
    scene_tall = scene[(scene[:, 2] >= WALL_HIGH) & (scene[:, 2] <= DOOR_HEAD)]
    scene_tall_t = turn(scene_tall, way)
    if args.no_scene:
        wall_runs, not_walls, nudged = thin, [], 0
        scene_tall_t = np.array([[1e6, 1e6]])
    else:
        wall_runs, not_walls, nudged = confirm_runs(thin, scene_tall_t)
    walls = [box_of_run(r, way, ceiling, float(np.clip(r["thick"], *WALL_THICK))) for r in wall_runs]
    slides = np.abs([r.get("slid", 0.0) for r in wall_runs]) * 100
    if len(slides):
        say(f"wall slides  median {np.median(slides):.1f} cm, max {slides.max():.1f} cm, "
            f"{(slides < 1).sum()} of {len(slides)} not moved")
    say(f"walls        scan's own wall direction {math.degrees(way) % 90:.1f} deg; {len(runs)} tall "
        f"straight runs -> {len(wall_runs)} walls ({nudged} slid <= {NUDGE * 100:.0f} cm onto the "
        f"scene's wall), {len(not_walls)} no wall in the scene + {len(thick)} too thick -> furniture")

    # Doorways.
    floor_t = cv2.morphologyEx((tgrid.count(turned[xyz[:, 2] < FLOOR_UP]) > 0).astype(np.uint8),
                               cv2.MORPH_CLOSE, kernel(5)).astype(bool)
    gaps, how = doorways(wall_runs, turn(path, way), floor_t, tgrid, scene_tall_t)
    doors = []

    for gap in gaps:
        mid = (gap["a0"] + gap["a1"]) / 2
        centre = np.array([gap["c"], mid]) if gap["vertical"] else np.array([mid, gap["c"]])
        xy = unturn(centre[None], way)[0]
        doors.append({"xy": [float(xy[0]), float(xy[1])], "width": float(gap["a1"] - gap["a0"]),
                      "angle": float(way + (math.pi / 2 if gap["vertical"] else 0.0)),
                      "evidence": gap["evidence"]})

    say(f"doorways     {len(doors)} gaps in its walls ({how['flown_through']} flown through, "
        f"{how['seen_open']} seen open); {how['closed_in_scene']} the scene has a wall across, dropped")

    # Floor.
    floor_cells = cv2.morphologyEx((grid.count(floor_xy) > 0).astype(np.uint8), cv2.MORPH_CLOSE,
                                   kernel(5)).astype(bool)

    # Furniture: the scan standing off the floor, away from walls; and the
    # tall things that are not walls.
    wall_mask = np.zeros(grid.shape, bool)

    for box in walls:
        wall_mask |= grid.stamp(procedural.corners_of(
            dict(box, size=[box["size"][0], box["size"][1] + 0.2, 0])))

    mid_band = (xyz[:, 2] > FLOOR_UP) & (xyz[:, 2] < FURNITURE_TOP)
    stood = grid.count(xyz[mid_band, :2])
    top = grid.top(xyz[mid_band])
    tall_top = grid.top(xyz[(xyz[:, 2] > FLOOR_UP) & (xyz[:, 2] <= ceiling - 0.1)])
    tall_cells = np.zeros(grid.shape, bool)

    for run in not_walls + thick:
        across = dict(run, c=(run["c0"] + run["c1"]) / 2)
        tall_cells |= grid.stamp(procedural.corners_of(
            box_of_run(across, way, ceiling, max(run["c1"] - run["c0"], CELL))))

    tall_cells &= cv2.dilate(tall.astype(np.uint8), kernel(3)).astype(bool)
    near_floor = cv2.dilate(floor_cells.astype(np.uint8), kernel(9)).astype(bool)
    low_cells = (stood >= 1) & ~cv2.dilate(tall.astype(np.uint8), kernel(3)).astype(bool) \
        & ~wall_mask & near_floor
    things, squared, specks = [], 0, 0

    for cells, standing_tall in ((tall_cells & ~wall_mask, True), (low_cells & ~tall_cells, False)):
        cells = cv2.morphologyEx(cells.astype(np.uint8), cv2.MORPH_CLOSE, kernel(3))
        cells = cv2.morphologyEx(cells, cv2.MORPH_OPEN, kernel(2))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(cells, connectivity=8)

        for label in range(1, count):
            blob = labels == label

            if stats[label][4] * CELL * CELL < SMALLEST_THING or stood[blob].sum() < FEWEST_BLOBS:
                specks += 1
                continue

            centre, size, deg, square = own_box(grid.world(blob), way)
            heights = (tall_top if standing_tall else top)[blob]
            heights = heights[heights > 0]
            squared += square
            things.append({"category": "tall furniture" if standing_tall else "furniture",
                           "centre": centre,
                           "size": [max(size[0], CELL), max(size[1], CELL),
                                    float(np.percentile(heights, 90)) if len(heights) else 0.5],
                           "angle": deg, "base": 0.0, "squared_to_walls": bool(square)})

    say(f"furniture    {len(things)} pieces from the scan ({squared} squared to its walls), "
        f"{specks} specks too small to be furniture")

    # Rooms.
    standing = np.zeros(grid.shape, bool)

    for thing in things:
        standing |= grid.stamp(procedural.footprint_of(thing))

    floor_all = cv2.morphologyEx((floor_cells | standing).astype(np.uint8), cv2.MORPH_CLOSE,
                                 kernel(5)).astype(bool)
    tall_things = np.zeros(grid.shape, bool)

    for thing in things:
        if thing["category"] == "tall furniture":
            tall_things |= grid.stamp(procedural.footprint_of(thing))

    rooms = rooms_from(floor_all, walls, doors, tall | tall_things, grid, ceiling)
    real_rooms = [r for r in rooms if r["is_room"]]
    say(f"rooms        {len(real_rooms)} rooms closed >= {ENCLOSED:.0%} by walls or tall things: "
        + ", ".join(f"{r['area']:.0f}" for r in real_rooms[:12])
        + (" ..." if len(real_rooms) > 12 else "") + " m2; "
        + f"{len(rooms) - len(real_rooms)} open floor areas not closed enough to be rooms "
        + f"({sum(r['area'] for r in rooms if not r['is_room']):.0f} m2)")

    # Occupancy: the same walls and furniture, on the same floor.
    solid = standing.copy()

    for box in walls:
        solid |= grid.stamp(procedural.corners_of(box))

    state = np.zeros(grid.shape, np.uint8)
    state[floor_all] = 1
    state[solid] = 2
    source = np.zeros(grid.shape, np.uint8)
    source[state > 0] = 1
    source[(state == 1) & ~(grid.count(floor_xy) > 0)] = 2
    say(f"occupancy    {(state == 1).sum() * CELL * CELL:.0f} m2 free, "
        f"{(state == 2).sum() * CELL * CELL:.0f} m2 occupied -- the same walls and furniture")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    layout = {
        "name": f"{fields['name']} (its scan)",
        "scene": fields.get("scene"),
        "helped": False,
        "grid": {"rows": grid.shape[0], "cols": grid.shape[1], "resolution": CELL,
                 "origin": [round(float(low[0]), 3), round(float(low[1]), 3)],
                 "codes": {"unknown": 0, "free": 1, "solid": 2}},
        "paper": [[float(low[0]), float(low[1])], [float(paper_high[0]), float(paper_high[1])]],
        "walls": {"outlines": [], "segments": [], "metres": 0.0},
        "wall_boxes": walls,
        "rooms": rooms,
        "objects": things,
        "doors": doors,
        "path": [[round(float(x), 3), round(float(y), 3)] for x, y in path],
        "points": {"count": int(len(xyz))},
        "ceiling_height": ceiling,
        "help": {
            "uses_house_plan": False,
            "source": "the scan (splat) blobs",
            "placed_by": "start spot",
            "scene_checks": {"blobs_dropped": int((~inside).sum()), "runs_not_walls": len(not_walls),
                             "walls_slid": int(nudged), "doorways_closed_in_scene": how["closed_in_scene"],
                             "slide_limit_m": NUDGE},
            "filled_m2": round(float((source == 2).sum() * CELL * CELL), 1),
        },
        "stats": {"rooms": len(real_rooms), "open_floor_areas": len(rooms) - len(real_rooms),
                  "objects": len(things),
                  "floor_m2": round(sum(r["area"] for r in rooms), 1)},
        "missing": [],
    }
    (out / "map.json").write_text(json.dumps(layout, indent=1))
    (out / "rolling.u8").write_bytes(state.tobytes())
    (out / "solid.u8").write_bytes(np.where(state == 2, 2, 0).astype(np.uint8).tobytes())
    (out / "source.u8").write_bytes(source.tobytes())
    # The coloured cloud every colour and the photo are taken from: each scan
    # blob spread over its own size, so the picture is as full as the Scan.
    size = np.clip(sizes[inside], 0.005, 0.05)
    rng = np.random.default_rng(0)
    spread = np.repeat(xyz, SPREAD, axis=0) + rng.standard_normal((len(xyz) * SPREAD, 3)) \
        * np.repeat(size, SPREAD, axis=0)
    (out / "points.f32").write_bytes(spread.astype(np.float32).tobytes())
    (out / "colours.u8").write_bytes(np.repeat(rgb, SPREAD, axis=0).astype(np.uint8).tobytes())

    for stale in ("point_source.u8", "flags.u8", "topdown.png"):
        (out / stale).unlink(missing_ok=True)

    step = 0.015
    (out / "topdown.json").write_text(json.dumps({
        "origin": [float(low[0]), float(low[1])], "metres_per_pixel": step,
        "size": [int((paper_high[0] - low[0]) / step), int((paper_high[1] - low[1]) / step)],
        "cut_height": 2.2, "from": "the scan's own blobs",
        "up": "+y of the map is up the picture"}, indent=1))
    say(f"written      {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splat", required=True, help="the scan, as splat_to_web wrote it, unplaced")
    parser.add_argument("--drone", required=True, help="the drone's own export (path, ceiling)")
    parser.add_argument("--record", required=True, help="the flight record (its start spot)")
    parser.add_argument("--scene", required=True, help="the scene's building shell, to confirm against")
    parser.add_argument("--out", required=True)
    parser.add_argument("--web-splat", help="also write the Scan view's file, placed the same way")
    parser.add_argument("--no-scene", action="store_true",
                        help="use the scene for nothing at all (to see what the scan alone gives)")
    main(parser.parse_args())
