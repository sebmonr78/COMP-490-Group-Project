"""Build the clean environment from dimensions, not from points.

The mesh made straight out of the cloud came out crumpled, and the reason
was measured: a wall in that cloud is 27 cm thick, so no surface fitter can
make one clean wall out of it. This takes the other road, the one every
"low poly" interior uses:

    numbers in            ->   geometry out
    room outlines              floor slabs
    room heights               walls, one box per run, doorways cut out
    furniture boxes            one box each, coloured by what it is

Nothing is guessed and nothing is generated: every piece is placed from a
measurement, so the result is repeatable, editable, and the same size as
the house. That is why it looks clean -- a wall is a box because a wall IS
a box, not because the points happened to lie flat.

Reads the same spatial data layer as everything else (tools/export_map.py
for the drone's own map, tools/truth_layout.py for the house as it really
is) and writes one mesh plus two pictures.

    python tools/procedural.py --map viewer/data/102816036_truth
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mesh_build  # noqa: E402

INSIDE = 0.10             # metres: the thinnest an inside wall may be
WIDEST = 0.34             # a gap wider than this is a space, not a wall
OUTSIDE = 0.22            # an outside wall's, until the house is measured


def measured_outside(fields):
    """Use the house's own outside wall, where truth_walls.py measured it.

    Inside walls are the gap between two room floors and need nothing from
    anyone. An outside wall has a room on one side and air on the other, so
    its thickness is not in the room list at all -- it has to be measured
    off the house, and until it is, the value above is a builder's guess.
    One house, one number, so it is set once here rather than threaded
    through every drawing that asks for a wall.
    """
    global OUTSIDE

    measured = (fields or {}).get("outside_wall")

    if measured:
        OUTSIDE = float(measured)

    return OUTSIDE
SKIRT = 0.06              # how thick a floor slab is
DOORWAY = 2.05            # metres: the top of a door opening
SAME_LINE = 0.06          # edges within this of one line are the same wall
SHORTEST = 0.25           # a wall run shorter than this is a corner artefact

# Game-style colours: flat, muted, and different enough to read apart.
WALL = (0.90, 0.88, 0.84)
CEILING = (0.82, 0.80, 0.78)

# Colours for rooms the DRONE named. A room the house named is coloured by
# what kind of room it is, because that is known. A room the drone named is
# not: it worked out that there is a room there and gave it a number, and
# nothing more. So those get a colour of their own, taken from the name --
# the same name is always the same colour, so two patches of floor the
# drone ran together into one room come out as one colour, which is the
# honest picture of what it concluded.
MINE = [
    (166, 196, 232), (180, 216, 184), (236, 206, 160), (218, 184, 222),
    (168, 214, 214), (232, 190, 178), (196, 200, 232), (206, 220, 172),
    (226, 212, 160), (186, 206, 210), (222, 194, 206), (176, 210, 198),
]


def room_tint(room, table, fallback):
    """What colour to fill a room with, whoever named it."""
    if room.get("named_by") == "drone":
        seed = sum((i + 1) * ord(c) for i, c in enumerate(room["name"]))
        shade = MINE[seed % len(MINE)]

        if max(fallback) <= 1.0:
            return tuple(v / 255.0 for v in shade)

        return shade

    return table.get(room.get("label") or "", fallback)

FLOOR = {
    "bedroom": (0.82, 0.72, 0.60),
    "kids' room": (0.84, 0.74, 0.66),
    "bathroom": (0.72, 0.80, 0.82),
    "toilet": (0.72, 0.80, 0.82),
    "kitchen": (0.78, 0.80, 0.74),
    "dining room": (0.84, 0.76, 0.62),
    "familyroom": (0.80, 0.74, 0.64),
    "tv": (0.78, 0.73, 0.68),
    "office": (0.76, 0.74, 0.70),
    "classroom": (0.78, 0.76, 0.70),
    "hallway": (0.74, 0.72, 0.70),
    "closet": (0.70, 0.67, 0.64),
    "laundryroom/mudroom": (0.74, 0.76, 0.74),
    "garage": (0.62, 0.62, 0.62),
    "other room": (0.76, 0.74, 0.71),
}

THINGS = {
    "seating": ((0.42, 0.52, 0.62), ("couch", "chair", "stool", "bench", "sofa")),
    "bed": ((0.56, 0.44, 0.58), ("bed",)),
    "table": ((0.62, 0.46, 0.32), ("table", "counter", "stand", "desk")),
    "storage": ((0.52, 0.42, 0.34), ("shelves", "cabinet", "wardrobe", "chest_of_drawers",
                                     "filing cabinets", "shoe racks", "kids' storage",
                                     "bathroom cabinets")),
    "appliance": ((0.46, 0.50, 0.54), ("fridge", "washer_dryer", "cookers", "tv",
                                       "laptop", "computing")),
    "bath": ((0.60, 0.72, 0.74), ("toilet", "shower", "bathtub", "bathroom vanity units",
                                  "bathroom", "shower heads & hoses")),
    "soft": ((0.66, 0.58, 0.50), ("carpet", "curtain", "picture", "mirror",
                                  "bulletin board", "calendars")),
}

OTHER = (0.58, 0.56, 0.54)


def colour_of(category):
    for colour, names in THINGS.values():
        if category in names:
            return colour

    for colour, names in THINGS.values():
        if any(name in category for name in names):
            return colour

    return OTHER


# ---------------------------------------------------------------------------
# Geometry, built by hand: everything here is a box or a flat slab
# ---------------------------------------------------------------------------

def corners(centre, size, angle):
    """The four corners of an upright box where it meets the floor."""
    half_x, half_y = size[0] / 2, size[1] / 2
    cos, sin = math.cos(angle), math.sin(angle)

    return [[centre[0] + cos * sx * half_x - sin * sy * half_y,
             centre[1] + sin * sx * half_x + cos * sy * half_y]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def footprint_of(thing):
    """Where a piece of furniture stands, as a four-cornered shape."""
    return corners(thing["centre"], thing["size"], math.radians(thing["angle"]))


def corners_of(wall):
    """The same, for a stretch of wall."""
    return corners(wall["centre"], wall["size"], wall["angle"])


class Model:
    """Somewhere to put triangles, with a colour on every corner."""

    def __init__(self):
        self.points, self.faces, self.colours = [], [], []

    def add(self, points, faces, colour):
        start = len(self.points)
        self.points.extend(points)
        self.colours.extend([colour] * len(points))
        self.faces.extend([[a + start, b + start, c + start] for a, b, c in faces])

    def box(self, centre, size, angle, colour, base=None):
        """An upright box: centre and size across the floor, plus a height."""
        low = 0.0 if base is None else base
        high = low + size[2]
        about = corners(centre, size, angle)

        points = [[x, y, low] for x, y in about] + [[x, y, high] for x, y in about]

        self.add(points, [
            [4, 5, 6], [4, 6, 7],            # top
            [0, 2, 1], [0, 3, 2],            # bottom
            [0, 1, 5], [0, 5, 4],            # sides
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ], colour)

    def slab(self, loop, top, thickness, colour):
        """A floor: the room's own outline, given a little depth."""
        faces = ear_clip(loop)

        if not faces:
            return

        count = len(loop)
        points = [[x, y, top] for x, y in loop] + \
                 [[x, y, top - thickness] for x, y in loop]

        walls = []

        for i in range(count):
            j = (i + 1) % count
            walls += [[i, j, j + count], [i, j + count, i + count]]

        self.add(points,
                 [[a, b, c] for a, b, c in faces] +
                 [[c + count, b + count, a + count] for a, b, c in faces] +
                 walls, colour)

    def mesh(self):
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.array(self.points, np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(np.array(self.faces, np.int32))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.array(self.colours, np.float64))
        mesh.compute_vertex_normals()

        return mesh


def ear_clip(loop):
    """Cut a flat outline into triangles, one ear at a time.

    A room is not a rectangle -- it has alcoves and L shapes -- so its floor
    cannot be drawn as a fan from one corner. Ear clipping handles any
    outline that does not cross itself, which is what a room is.
    """
    points = np.array(loop, float)
    count = len(points)

    if count < 3:
        return []

    area = 0.5 * np.sum(points[:, 0] * np.roll(points[:, 1], -1) -
                        points[:, 1] * np.roll(points[:, 0], -1))
    order = list(range(count)) if area > 0 else list(range(count))[::-1]
    faces = []
    guard = 0

    def turn(a, b, c):
        return ((points[b][0] - points[a][0]) * (points[c][1] - points[a][1]) -
                (points[b][1] - points[a][1]) * (points[c][0] - points[a][0]))

    def inside(a, b, c, p):
        d1, d2, d3 = turn(a, b, p), turn(b, c, p), turn(c, a, p)
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    while len(order) > 3 and guard < 4 * count:
        guard += 1

        for i in range(len(order)):
            a, b, c = order[i - 1], order[i], order[(i + 1) % len(order)]

            if turn(a, b, c) <= 1e-9:
                continue

            if any(inside(a, b, c, p) for p in order if p not in (a, b, c)):
                continue

            faces.append([a, b, c])
            order.pop(i)
            break
        else:
            break

    if len(order) == 3:
        faces.append(list(order))

    return faces


# ---------------------------------------------------------------------------
# Walls: every room edge, merged so a shared wall is built once
# ---------------------------------------------------------------------------

def wall_runs(rooms, openings):
    """One box per stretch of wall, with doorways taken out."""
    return [piece for wall in merge_edges(rooms)
            for piece in cut_doorways(wall, openings)]


class Floors:
    """Asks "is this spot on a room floor?", by drawing the rooms once.

    A wall is not a thing the plan lists: it is the gap between two room
    floors, or the air just outside a lone one. To build it the right
    thickness the gap has to be measured, so the floors are painted at
    2 cm and then walked across.
    """

    STEP = 0.02

    def __init__(self, rooms):
        corners = np.array([p for room in rooms for p in room["polygons"][0]], float)
        self.low = corners.min(axis=0) - 0.6
        high = corners.max(axis=0) + 0.6
        cols = int((high[0] - self.low[0]) / self.STEP) + 1
        rows = int((high[1] - self.low[1]) / self.STEP) + 1
        self.mask = np.zeros((rows, cols), np.uint8)

        for room in rooms:
            loop = np.array(room["polygons"][0], float)
            spots = np.round((loop - self.low) / self.STEP).astype(np.int32)
            cv2.fillPoly(self.mask, [spots], 1)

    def inside(self, spot):
        col = int(round((spot[0] - self.low[0]) / self.STEP))
        row = int(round((spot[1] - self.low[1]) / self.STEP))

        if not (0 <= row < self.mask.shape[0] and 0 <= col < self.mask.shape[1]):
            return False

        return bool(self.mask[row, col])

    def reach(self, start, way, far=WIDEST):
        """How far from here, that way, until floor. None if there is none."""
        steps = int(far / self.STEP) + 1

        for step in range(1, steps + 1):
            if self.inside(start + way * (step * self.STEP)):
                return step * self.STEP

        return None


def dedupe(walls):
    """Two rooms either side of one gap each build it. Keep one."""
    kept = {}

    for wall in walls:
        angle = math.atan2(wall["along"][1], wall["along"][0]) % math.pi
        key = (round(angle / 0.02), round(wall["offset"] / 0.05))
        same = kept.setdefault(key, [])
        start, end = wall["span"]

        for other in same:
            if start <= other["span"][1] + 0.02 and other["span"][0] <= end + 0.02:
                other["span"] = (min(start, other["span"][0]),
                                 max(end, other["span"][1]))
                other["top"] = max(other["top"], wall["top"])
                other["thickness"] = max(other["thickness"], wall["thickness"])
                break
        else:
            same.append(wall)

    return [wall for same in kept.values() for wall in same]


def merge_edges(rooms):
    """Every stretch of wall in the house, each built once.

    Two rooms that sit side by side each draw the same wall as their own
    edge. Built naively that is two walls in one place, and the inside of
    the house ends up 20 cm smaller than it is. So edges that lie on one
    line are gathered, their overlapping stretches merged, and what touches
    two rooms becomes a single inside wall.
    """
    floors = Floors(rooms)
    lines = {}

    for room in rooms:
        loop = room["polygons"][0]
        top = room.get("height") or 2.6

        for i in range(len(loop)):
            a = np.array(loop[i], float)
            b = np.array(loop[(i + 1) % len(loop)], float)
            run = np.linalg.norm(b - a)

            if run < 1e-6:
                continue

            along = (b - a) / run
            angle = math.atan2(along[1], along[0]) % math.pi      # a wall has no front
            along = np.array([math.cos(angle), math.sin(angle)])
            across = np.array([-along[1], along[0]])

            key = (round(angle / 0.02), round(float(a @ across) / SAME_LINE))
            start, end = sorted((float(a @ along), float(b @ along)))

            lines.setdefault(key, {"along": along, "across": across,
                                   "offset": float(a @ across), "spans": []})
            lines[key]["spans"].append((start, end, top))

    walls = []

    for line in lines.values():
        spans = sorted(line["spans"])
        merged = [list(spans[0])]
        touching = [1]

        for start, end, top in spans[1:]:
            if start <= merged[-1][1] + 0.02:
                merged[-1][1] = max(merged[-1][1], end)
                merged[-1][2] = max(merged[-1][2], top)
                touching[-1] += 1
            else:
                merged.append([start, end, top])
                touching.append(1)

        for (start, end, top), _ in zip(merged, touching):
            if end - start < SHORTEST:
                continue

            across = line["across"]
            seat = (start + end) / 2 * line["along"] + line["offset"] * across
            plus = floors.reach(seat, across)
            minus = floors.reach(seat, -across)
            close = 2.5 * Floors.STEP            # the room's own floor, right here

            if (plus or 9) <= close and (minus or 9) <= close:
                continue                         # two rooms meeting in the open
            elif (plus or 9) <= close:
                away, gap = -across, minus       # the room is on the plus side
            elif (minus or 9) <= close:
                away, gap = across, plus
            else:
                away, gap = across, None         # an edge with no floor beside it

            thickness = max(gap, INSIDE) if gap else OUTSIDE
            offset = line["offset"] + float(away @ across) * thickness / 2

            walls.append({
                "along": line["along"],
                "across": across,
                "offset": offset,
                "span": (start, end),
                "top": top,
                "thickness": thickness,
            })

    return dedupe(walls)


def cut_doorways(wall, openings):
    """Take the door openings out of a wall, and put the lintel back."""
    start, end = wall["span"]
    gaps = []

    for centre, width in openings:
        place = np.array(centre, float)

        if abs(float(place @ wall["across"]) - wall["offset"]) > 0.45:
            continue

        middle = float(place @ wall["along"])

        if middle < start - 0.2 or middle > end + 0.2:
            continue

        gaps.append((max(start, middle - width / 2), min(end, middle + width / 2)))

    pieces = []
    gaps.sort()
    here = start

    for gap_start, gap_end in gaps:
        if gap_start - here > 0.05:
            pieces.append((here, gap_start, 0.0, wall["top"]))

        if wall["top"] > DOORWAY:                      # the bit over the door
            pieces.append((gap_start, gap_end, DOORWAY, wall["top"]))

        here = max(here, gap_end)

    if end - here > 0.05:
        pieces.append((here, end, 0.0, wall["top"]))

    built = []

    for low_end, high_end, bottom, top in pieces:
        run = high_end - low_end

        if run < 0.02 or top - bottom < 0.02:
            continue

        middle = (low_end + high_end) / 2
        place = middle * wall["along"] + wall["offset"] * wall["across"]

        built.append({
            "centre": [float(place[0]), float(place[1])],
            "size": [run, wall["thickness"], top - bottom],
            "angle": math.atan2(wall["along"][1], wall["along"][0]),
            "base": bottom,
        })

    return built


# ---------------------------------------------------------------------------

def build(fields, args):
    model = Model()
    rooms = [r for r in fields["rooms"] if not r.get("outdoors")]

    if args.rooms:
        wanted = {name.strip().lower() for name in args.rooms.split(",")}
        rooms = [r for r in rooms
                 if r["name"].lower() in wanted or r.get("label", "").lower() in wanted]

    inside = {r["name"] for r in rooms}

    openings = [(door["xy"], max(door.get("width", 0.9), 0.8))
                for door in fields.get("doors", [])]

    for room in rooms:
        model.slab(room["polygons"][0], 0.0, SKIRT,
                   room_tint(room, FLOOR, (0.76, 0.74, 0.71)))

    walls = wall_runs(rooms, openings)

    for wall in walls:
        model.box(wall["centre"], wall["size"], wall["angle"], WALL, base=wall["base"])

    kept = 0

    for thing in fields.get("objects", []):
        if thing.get("room") and inside and thing["room"] not in inside:
            continue

        size = thing["size"]

        if min(size[0], size[1]) < 0.05 or size[2] < 0.03:
            continue

        model.box(thing["centre"], size, math.radians(thing["angle"]),
                  colour_of(thing["category"]), base=thing.get("base", 0.0))
        kept += 1

    return model, rooms, walls, kept


def main(args):
    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())

    print(f"{fields['name']}")

    model, rooms, walls, things = build(fields, args)

    metres = sum(w["size"][0] for w in walls if w["base"] == 0.0)
    floor = sum(r["area"] for r in rooms)

    print(f"  rooms      {len(rooms)}, {floor:.0f} m2")
    print(f"  walls      {len(walls)} pieces, {metres:.0f} m of wall")
    print(f"  furniture  {things} boxes")
    print(f"  geometry   {len(model.faces):,} triangles, {len(model.points):,} corners")

    mesh = model.mesh()
    out = PROJECT_ROOT / "outputs" / "viewer_check"
    out.mkdir(parents=True, exist_ok=True)

    # Ordinary model files, not a picture: .glb opens in Blender, in a
    # browser with three.js, in Unity, in Windows' own 3D viewer. Nothing
    # here has to go through this program again.
    for kind in ("ply", "glb", "obj"):
        o3d.io.write_triangle_mesh(str(where / f"clean.{kind}"), mesh)

    sizes = ", ".join(f"{kind} {(where / f'clean.{kind}').stat().st_size / 1024:.0f} kB"
                      for kind in ("ply", "glb", "obj"))
    print(f"  saved      {where / 'clean.*'}  ({sizes})")

    if args.subdivide:
        mesh = mesh.subdivide_midpoint(number_of_iterations=args.subdivide)
        mesh.compute_vertex_normals()

    tag = args.name or where.name

    for grey, kind in ((False, "colour"), (True, "grey")):
        drawn = mesh_build.draw(mesh, out, f"E_{tag}_{kind}.png", grey=grey,
                                yaw=args.yaw, tilt=args.tilt, cull=True)

        if drawn:
            print(f"  {drawn}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="an export folder")
    parser.add_argument("--rooms", help="only these rooms, by name or kind")
    parser.add_argument("--name", help="what to call the pictures")
    parser.add_argument("--yaw", type=float, default=0.6)
    parser.add_argument("--tilt", type=float, default=0.95)
    parser.add_argument("--subdivide", type=int, default=2,
                        help="split triangles this many times before drawing")

    main(parser.parse_args())
