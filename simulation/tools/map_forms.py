"""The nine forms of one map.

Every picture here comes out of the SAME spatial data layer -- room
outlines, heights, furniture boxes, and one orthographic photograph. They
are not nine maps; they are nine ways of reading one environment, which is
why they line up pixel for pixel and metre for metre.

    1  grey 3D          shape alone: geometry, positions, dimensions
    2  realistic 3D     the same geometry wearing the house's own colours
    3  simplified 3D    flat colours by what a thing is
    4  top-down photo   orthographic, so a ruler works on it
    5  floor plan       rooms by colour, with names and sizes
    6  occupancy grid   free / occupied / unknown, for planning a route
    7  height map       how high things stand
    8  semantic map     walls, floor, furniture, doors, by class
    9  point cloud      the raw form everything else is built from

    python tools/map_forms.py --map viewer/data/102816036_truth
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mesh_build  # noqa: E402
import procedural  # noqa: E402

PAPER = 0.02              # metres per pixel for the flat maps
EDGE = 0.8                # metres of paper around the house
TILE = 0.08               # metres: how finely the floor is coloured in form 2

STAGE = mesh_build.STAGE
INK = (30, 30, 34)
PAGE = (247, 245, 240)

# Form 5: a room's colour says what kind of room it is.
KIND = {
    "bedroom": (196, 176, 226), "kids' room": (206, 186, 232),
    "bathroom": (168, 214, 224), "toilet": (168, 214, 224),
    "kitchen": (176, 214, 180), "dining room": (236, 206, 150),
    "familyroom": (240, 200, 160), "tv": (232, 196, 170),
    "office": (200, 206, 226), "classroom": (204, 210, 222),
    "hallway": (222, 222, 222), "closet": (206, 200, 192),
    "laundryroom/mudroom": (196, 216, 212), "other room": (218, 214, 208),
}

room_tint = procedural.room_tint

# Form 8: the classes, in the colours the brief asked for.
CLASS = {
    "wall": (40, 90, 220), "floor": (40, 170, 90),
    "furniture": (220, 60, 60), "door": (250, 205, 40),
}


class Sheet:
    """A sheet of paper in world metres, which pixels can be drawn on."""

    def __init__(self, low, high, resolution, background):
        self.low, self.resolution = np.array(low, float), resolution
        self.cols = int(round((high[0] - low[0]) / resolution))
        self.rows = int(round((high[1] - low[1]) / resolution))
        self.image = np.full((self.rows, self.cols, 3), background, np.uint8)

    def at(self, points):
        points = np.atleast_2d(np.array(points, float))
        columns = (points[:, 0] - self.low[0]) / self.resolution
        rows = self.rows - (points[:, 1] - self.low[1]) / self.resolution

        return np.stack([columns, rows], axis=1).round().astype(np.int32)

    def fill(self, loop, colour, image=None):
        cv2.fillPoly(self.image if image is None else image,
                     [self.at(loop)], colour, cv2.LINE_AA)

    def line(self, a, b, colour, metres):
        cv2.line(self.image, tuple(self.at(a)[0]), tuple(self.at(b)[0]), colour,
                 max(int(round(metres / self.resolution)), 1), cv2.LINE_AA)

    def outline(self, loop, colour, metres):
        cv2.polylines(self.image, [self.at(loop)], True, colour,
                      max(int(round(metres / self.resolution)), 1), cv2.LINE_AA)

    def write(self, xy, words, colour, size=0.5, weight=1):
        where = self.at(xy)[0]
        (wide, tall), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_DUPLEX, size, weight)
        cv2.putText(self.image, words, (where[0] - wide // 2, where[1] + tall // 2),
                    cv2.FONT_HERSHEY_DUPLEX, size, colour, weight, cv2.LINE_AA)

    def save(self, path):
        cv2.imwrite(str(path), self.image[:, :, ::-1])

        return path


def bounds(rooms):
    corners = np.array([p for room in rooms for p in room["polygons"][0]], float)

    return corners.min(axis=0) - EDGE, corners.max(axis=0) + EDGE


def indoor(fields):
    return [r for r in fields["rooms"] if not r.get("outdoors")]


def things_in(fields, rooms):
    names = {r["name"] for r in rooms}

    return [t for t in fields.get("objects", [])
            if (not t.get("room") or t["room"] in names)
            and min(t["size"][0], t["size"][1]) >= 0.05 and t["size"][2] >= 0.03]


def walls_of(fields, rooms, openings):
    """The walls to draw: the map's own measured ones when it has them
    (drone_layout.py writes them, doorways already cut out), otherwise the
    ones the room outlines imply."""
    if fields and fields.get("wall_boxes"):
        return fields["wall_boxes"]

    return procedural.wall_runs(rooms, openings)


def box_corners(thing):
    return procedural.footprint_of(thing)


# ---------------------------------------------------------------------------
# The photograph, and reading colours off it
# ---------------------------------------------------------------------------

class Photo:
    """The orthographic shot, with the world coordinates to find things on it."""

    def __init__(self, where):
        self.picture = None
        placing = where / "topdown.json"

        if not placing.exists() or not (where / "topdown.png").exists():
            return

        self.placing = json.loads(placing.read_text())
        self.picture = cv2.imread(str(where / "topdown.png"))[:, :, ::-1]
        self.low = np.array(self.placing["origin"], float)
        self.resolution = float(self.placing["metres_per_pixel"])

    def colour_at(self, points, default=(150, 150, 150)):
        """The house's own colour where these points are, 0-1."""
        if self.picture is None:
            return np.tile(np.array(default, float) / 255.0, (len(points), 1))

        height, width = self.picture.shape[:2]
        columns = ((points[:, 0] - self.low[0]) / self.resolution).round().astype(int)
        rows = (height - (points[:, 1] - self.low[1]) / self.resolution).round().astype(int)

        inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        found = np.tile(np.array(default, float), (len(points), 1))
        found[inside] = self.picture[rows[inside], columns[inside]]

        return found / 255.0


class Cloud:
    """The drone's own coloured points, to vote a thing's colour from."""

    BUCKET = 32           # colour steps: 8 a channel, so shades of one colour agree
    FEWEST = 20           # points needed before a vote counts

    def __init__(self, where):
        self.tree = None
        places, tints = where / "points.f32", where / "colours.u8"

        if not places.exists() or not tints.exists():
            return

        from scipy.spatial import cKDTree

        self.xyz = np.frombuffer(places.read_bytes(), np.float32).reshape(-1, 3)
        self.rgb = np.frombuffer(tints.read_bytes(), np.uint8).reshape(-1, 3)[:len(self.xyz)]
        self.tree = cKDTree(self.xyz[:, :2])

    def majority(self, thing):
        """The colour most of the measured points inside this box share, 0-1,
        or None when too few were measured there to say."""
        if self.tree is None:
            return None

        sx, sy, sz = (float(v) for v in thing["size"])
        cx, cy = (float(v) for v in thing["centre"][:2])
        base = float(thing.get("base", 0.0))
        near = self.tree.query_ball_point([cx, cy], 0.5 * math.hypot(sx, sy))

        if len(near) < self.FEWEST:
            return None

        near = np.asarray(near)
        a = math.radians(float(thing["angle"]))
        dx, dy = self.xyz[near, 0] - cx, self.xyz[near, 1] - cy
        along = dx * math.cos(a) + dy * math.sin(a)
        across = -dx * math.sin(a) + dy * math.cos(a)
        z = self.xyz[near, 2]

        inside = ((np.abs(along) <= sx / 2) & (np.abs(across) <= sy / 2)
                  & (z >= base - 0.02) & (z <= base + sz + 0.02))

        if inside.sum() < self.FEWEST:
            return None

        tints = self.rgb[near[inside]].astype(np.int64)
        bucket = (tints // self.BUCKET) @ np.array([64, 8, 1])
        winner = np.bincount(bucket).argmax()

        return tuple(tints[bucket == winner].mean(axis=0) / 255.0)

    def floor_colour(self, room):
        """The colour most of the floor points measured in this room share."""
        if self.tree is None:
            return None

        from matplotlib.path import Path as Outline

        loop = np.array(room["polygons"][0], float)
        low, high = loop.min(axis=0), loop.max(axis=0)
        near = ((self.xyz[:, 0] >= low[0]) & (self.xyz[:, 0] <= high[0])
                & (self.xyz[:, 1] >= low[1]) & (self.xyz[:, 1] <= high[1])
                & (np.abs(self.xyz[:, 2]) <= 0.05))
        index = np.nonzero(near)[0]

        if len(index) < self.FEWEST:
            return None

        index = index[Outline(loop).contains_points(self.xyz[index, :2])]

        if len(index) < self.FEWEST:
            return None

        tints = self.rgb[index].astype(np.int64)
        bucket = (tints // self.BUCKET) @ np.array([64, 8, 1])
        winner = np.bincount(bucket).argmax()

        return tuple(tints[bucket == winner].mean(axis=0) / 255.0)


# ---------------------------------------------------------------------------
# The three 3D forms
# ---------------------------------------------------------------------------

def solid_model(fields, rooms, things, photo, real, cloud=None):
    """The procedural house, flat-coloured or wearing the photograph."""
    model = procedural.Model()
    openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in fields.get("doors", [])]

    for room in rooms:
        colour = room_tint(room, procedural.FLOOR, (0.76, 0.74, 0.71))

        floor = cloud.floor_colour(room) if (real and cloud is not None) else None

        if floor is not None:
            model.slab(room["polygons"][0], 0.0, procedural.SKIRT, floor)
        elif real:
            tile_floor(model, room, photo)
        else:
            model.slab(room["polygons"][0], 0.0, procedural.SKIRT, colour)

    for wall in walls_of(fields, rooms, openings):
        colour = procedural.WALL

        if real and cloud is not None:
            # A wall wears the colour most of the scan on its faces shares.
            faces = dict(wall, size=[wall["size"][0], wall["size"][1] + 0.2, wall["size"][2]],
                         angle=math.degrees(wall["angle"]))
            colour = cloud.majority(faces) or colour

        model.box(wall["centre"], wall["size"], wall["angle"],
                  colour, base=wall["base"])

    for thing in things:
        if real:
            # The middle of a chair can land on the rug under it, so the
            # colour is taken over the whole footprint and the middle of
            # those values is used.
            about = np.array(procedural.footprint_of(thing), float)
            spread = np.linspace(-0.35, 0.35, 5)
            middle = np.array(thing["centre"], float)
            grid = np.array([middle + [dx * (about[:, 0].ptp()), dy * (about[:, 1].ptp())]
                             for dx in spread for dy in spread])
            colour = cloud.majority(thing) if cloud is not None else None

            # Nothing measured inside it to vote with: the top view's colour.
            if colour is None:
                colour = tuple(np.median(photo.colour_at(grid), axis=0))
        else:
            colour = procedural.colour_of(thing["category"])

        model.box(thing["centre"], thing["size"], math.radians(thing["angle"]),
                  colour, base=thing.get("base", 0.0))

    return model


def tile_floor(model, room, photo):
    """The room's floor as small tiles, each taking its colour from the photo.

    This is what makes form 2 realistic rather than merely coloured: the
    rug, the tiling and the boards are all there, because the floor is
    coloured where it actually is rather than by what kind of room it is.
    """
    loop = np.array(room["polygons"][0], float)
    low, high = loop.min(axis=0), loop.max(axis=0)

    cols = max(int(np.ceil((high[0] - low[0]) / TILE)), 1)
    rows = max(int(np.ceil((high[1] - low[1]) / TILE)), 1)

    xs = low[0] + (np.arange(cols) + 0.5) * TILE
    ys = low[1] + (np.arange(rows) + 0.5) * TILE
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)

    keep = np.array([cv2.pointPolygonTest(loop.astype(np.float32),
                                          (float(x), float(y)), False) >= 0
                     for x, y in grid])

    if not keep.any():
        model.slab(room["polygons"][0], 0.0, procedural.SKIRT, (0.7, 0.7, 0.7))
        return

    middles = grid[keep]
    colours = photo.colour_at(middles)
    half = TILE / 2

    for (x, y), colour in zip(middles, colours):
        model.add([[x - half, y - half, 0.0], [x + half, y - half, 0.0],
                   [x + half, y + half, 0.0], [x - half, y + half, 0.0]],
                  [[0, 1, 2], [0, 2, 3]], tuple(colour))


# ---------------------------------------------------------------------------
# The flat forms
# ---------------------------------------------------------------------------

def floor_plan(fields, rooms, things, low, high, out):
    """Form 5: rooms by colour, with their names and their sizes."""
    sheet = Sheet(low, high, PAPER, PAGE)

    for room in rooms:
        # Floor not closed in enough to be a room is drawn plain and unnamed.
        tint = ((232, 230, 226) if room.get("is_room") is False
                else room_tint(room, KIND, (216, 212, 206)))
        sheet.fill(room["polygons"][0], tint)

    for thing in things:
        sheet.fill(box_corners(thing), (252, 250, 247))
        sheet.outline(box_corners(thing), (120, 118, 114), 0.03)

    openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in fields.get("doors", [])]
    walls = walls_of(fields, rooms, openings)

    for wall in walls:
        if wall["base"] > 0.0:                    # the piece over a doorway
            continue

        sheet.fill(procedural.corners_of(wall), INK)

    # A doorway is already a gap in the wall; it is marked with a threshold
    # lying along that wall rather than a symbol on top of it, so the plan
    # stays clean and the opening still reads as a way through.
    standing = [w for w in walls if w["base"] == 0.0]

    for door, width in openings:
        if not standing:
            break

        near = min(standing, key=lambda w: (w["centre"][0] - door[0]) ** 2
                   + (w["centre"][1] - door[1]) ** 2)

        sheet.fill(procedural.corners(door, [width, near["size"][1] * 1.4, 0],
                                      near["angle"]), (150, 180, 220))

    for room in rooms:
        if room["area"] < 0.8 or room.get("is_room") is False:
            continue

        name = room["name"].split(".")[0]
        roomy = room["area"] > 6.0
        size = 0.52 if roomy else 0.36

        sheet.write(room["centre"], name, (40, 40, 44), size)

        if room["area"] > 3.0:
            sheet.write([room["centre"][0], room["centre"][1] - (0.45 if roomy else 0.32)],
                        f"{room['length']:.1f} x {room['width']:.1f} m",
                        (90, 90, 96), size * 0.8)

    return sheet.save(out / "5_floor_plan.png")


def occupancy(fields, where, rooms, things, low, high, out):
    """Form 6: free, occupied, unknown -- the map a route is planned on.

    Where a real grid was recorded, that grid is what is drawn, holes and
    all: an occupancy map whose unknown parts have been quietly filled in
    is no longer an occupancy map. If some of it was filled from a plan,
    those cells are drawn in their own tone and say so.
    """
    sheet = Sheet(low, high, PAPER, (128, 128, 128))
    grid = fields.get("grid") or {}

    if (where / "rolling.u8").exists() and grid:
        rows, cols = grid["rows"], grid["cols"]
        cell = grid["resolution"]
        corner = np.array(grid["origin"], float)

        state = np.frombuffer((where / "rolling.u8").read_bytes(),
                              np.uint8).reshape(rows, cols)
        source = (np.frombuffer((where / "source.u8").read_bytes(), np.uint8)
                  .reshape(rows, cols) if (where / "source.u8").exists()
                  else np.ones((rows, cols), np.uint8))

        down, across = np.mgrid[0:sheet.rows, 0:sheet.cols]
        x = low[0] + (across + 0.5) * PAPER
        y = low[1] + (sheet.rows - down - 0.5) * PAPER

        col = np.clip(((x - corner[0]) / cell).astype(int), 0, cols - 1)
        row = np.clip(((y - corner[1]) / cell).astype(int), 0, rows - 1)

        here, from_plan = state[row, col], source[row, col] == 2

        sheet.image[here == 1] = (252, 252, 252)
        sheet.image[(here == 1) & from_plan] = (214, 226, 238)
        sheet.image[here == 2] = (16, 16, 16)

        cv2.putText(sheet.image, "white: the drone saw free   blue: small gaps closed"
                    "   black: occupied   grey: unknown", (24, 34),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, (60, 60, 66), 1, cv2.LINE_AA)

        return sheet.save(out / "6_occupancy.png")

    for room in rooms:
        sheet.fill(room["polygons"][0], (252, 252, 252))

    for wall in walls_of(fields, rooms, []):
        if wall["base"] == 0.0:
            sheet.fill(procedural.corners_of(wall), (16, 16, 16))

    for thing in things:
        sheet.fill(box_corners(thing), (16, 16, 16))

    return sheet.save(out / "6_occupancy.png")


def height_map(rooms, things, low, high, out, fields=None):
    """Form 7: how high the tallest thing is, square by square."""
    sheet = Sheet(low, high, PAPER, 0)
    tallest = np.zeros((sheet.rows, sheet.cols), np.float32)

    def stamp(loop, height):
        patch = np.zeros_like(tallest)
        cv2.fillPoly(patch, [sheet.at(loop)], float(height))
        np.maximum(tallest, patch, out=tallest)

    for room in rooms:
        stamp(room["polygons"][0], 0.01)

    for thing in things:
        stamp(box_corners(thing), thing.get("base", 0.0) + thing["size"][2])

    for wall in walls_of(fields, rooms, []):
        if wall["base"] == 0.0:
            stamp(procedural.corners_of(wall), wall["size"][2])

    ceiling = max(float(tallest.max()), 1.0)
    shades = cv2.applyColorMap(
        np.clip(tallest / ceiling * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    picture = shades[:, :, ::-1].copy()
    picture[tallest <= 0] = (24, 24, 28)

    # A strip down the side saying what the colours mean.
    for i in range(260):
        shade = cv2.applyColorMap(
            np.array([[255 - int(i / 260 * 255)]], np.uint8), cv2.COLORMAP_TURBO)
        picture[40 + i, picture.shape[1] - 45:picture.shape[1] - 20] = shade[0, 0, ::-1]

    cv2.putText(picture, f"{ceiling:.1f} m", (picture.shape[1] - 105, 48),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(picture, "floor", (picture.shape[1] - 95, 305),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)

    cv2.imwrite(str(out / "7_height.png"), picture[:, :, ::-1])

    return out / "7_height.png"


def semantic(fields, rooms, things, low, high, out):
    """Form 8: everything coloured by what it IS."""
    sheet = Sheet(low, high, PAPER, (24, 24, 28))

    for room in rooms:
        sheet.fill(room["polygons"][0], CLASS["floor"])

    for thing in things:
        sheet.fill(box_corners(thing), CLASS["furniture"])

    openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in fields.get("doors", [])]

    standing = [w for w in walls_of(fields, rooms, openings) if w["base"] == 0.0]

    for wall in standing:
        sheet.fill(procedural.corners_of(wall), CLASS["wall"])

    # A doorway fills its own gap in the wall, at that wall thickness,
    # rather than being a blob dropped on top of one.
    for door, width in openings:
        if not standing:
            break

        near = min(standing, key=lambda w: (w["centre"][0] - door[0]) ** 2
                   + (w["centre"][1] - door[1]) ** 2)

        sheet.fill(procedural.corners(door, [width, near["size"][1], 0],
                                      near["angle"]), CLASS["door"])

    for i, (name, colour) in enumerate(CLASS.items()):
        top = 30 + i * 34
        cv2.rectangle(sheet.image, (30, top), (62, top + 24), colour, -1)
        cv2.putText(sheet.image, name, (72, top + 19), cv2.FONT_HERSHEY_DUPLEX,
                    0.55, (240, 240, 240), 1, cv2.LINE_AA)

    return sheet.save(out / "8_semantic.png")


def point_cloud(mesh, where, out, yaw, tilt, count=220_000):
    """Form 9: loose points, with no surface -- what a sensor actually gives.

    If the map folder holds a real cloud, that is the honest answer and it
    is used. Otherwise the surface is sampled back down into points, which
    shows the form even where no run has been flown.
    """
    stored = where / "points.f32"

    if stored.exists():
        points = np.frombuffer(stored.read_bytes(), np.float32).reshape(-1, 3)
        taken = np.random.default_rng(0).choice(len(points), min(count, len(points)),
                                                replace=False)
        points = points[taken].astype(np.float64)
    else:
        points = np.asarray(mesh.sample_points_uniformly(number_of_points=count).points)

    # Coloured by height, which is how a cloud is usually read: it shows
    # the floor, what stands on it and the walls, with no surface at all.
    above = points[:, 2]
    shade = np.clip((above - above.min()) / max(above.ptp(), 0.5) * 255, 0, 255)
    colours = cv2.applyColorMap(shade.astype(np.uint8),
                                cv2.COLORMAP_TURBO)[:, 0, ::-1]

    size = (1200, 1700)
    centre = points.mean(axis=0)
    span = np.percentile(points[:, :2], [1, 99], axis=0)
    scale = 0.80 * min(size[1] / max(span[1, 0] - span[0, 0], 1),
                       size[0] / max(span[1, 1] - span[0, 1], 1))

    cols, rows, depth = mesh_build.project(points, yaw, tilt, centre, scale, size)

    picture = np.full((*size, 3), STAGE, np.uint8)
    order = np.argsort(-depth)
    inside = (cols[order] >= 1) & (cols[order] < size[1] - 1) & \
             (rows[order] >= 1) & (rows[order] < size[0] - 1)

    down, across = rows[order][inside], cols[order][inside]
    ink = colours[order][inside]

    # Two pixels across, so a point reads as a point and not as dust.
    for drow in (0, 1):
        for dcol in (0, 1):
            picture[down + drow, across + dcol] = ink

    cv2.imwrite(str(out / "9_point_cloud.png"), picture[:, :, ::-1])

    return out / "9_point_cloud.png"


# ---------------------------------------------------------------------------

def main(args):
    started = time.monotonic()

    def say(line):
        print(f"  {line}   [{time.monotonic() - started:.0f}s]", flush=True)

    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())
    rooms, things = indoor(fields), None
    things = things_in(fields, rooms)
    procedural.measured_outside(fields)
    low, high = bounds(rooms)

    if args.frame:
        # Someone else's paper: the whole house, so what is missing shows.
        other = json.loads((Path(args.frame) / "map.json").read_text())
        procedural.measured_outside(other)
        low, high = bounds([r for r in other["rooms"] if not r.get("outdoors")])

    if fields.get("paper"):
        # A map that carries its own sheet: every form is drawn on it.
        low, high = np.array(fields["paper"][0], float), np.array(fields["paper"][1], float)

    out = PROJECT_ROOT / "outputs" / "map_forms" / where.name
    out.mkdir(parents=True, exist_ok=True)

    print(f"{fields['name']}: {len(rooms)} rooms, {len(things)} things, "
          f"{high[0] - low[0]:.1f} x {high[1] - low[1]:.1f} m")

    photo = Photo(where)

    if photo.picture is None:
        print("  (no top-down photo yet: run tools/topdown_photo.py for forms 2 and 4)")

    simple = solid_model(fields, rooms, things, photo, real=False).mesh()

    mesh_build.draw(simple, out, "1_grey_3d.png", grey=True,
                    yaw=args.yaw, tilt=args.tilt, cull=True)
    say("1  grey 3D")

    mesh_build.draw(simple, out, "3_simple_3d.png", grey=False,
                    yaw=args.yaw, tilt=args.tilt, cull=True)
    say("3  simplified 3D")

    if photo.picture is not None:
        real = solid_model(fields, rooms, things, photo, real=True, cloud=Cloud(where)).mesh()
        mesh_build.draw(real, out, "2_realistic_3d.png", grey=False,
                        yaw=args.yaw, tilt=args.tilt, cull=True, contrast=0.45)
        say(f"2  realistic 3D ({len(real.triangles):,} triangles)")

        cv2.imwrite(str(out / "4_topdown_photo.png"), photo.picture[:, :, ::-1])
        say("4  top-down photo")

    floor_plan(fields, rooms, things, low, high, out)
    say("5  floor plan")

    occupancy(fields, where, rooms, things, low, high, out)
    say("6  occupancy grid")

    height_map(rooms, things, low, high, out, fields)
    say("7  height map")

    semantic(fields, rooms, things, low, high, out)
    say("8  semantic map")

    point_cloud(simple, where, out, args.yaw, args.tilt)
    say("9  point cloud")

    print(f"  all nine in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="an export folder")
    parser.add_argument("--frame", default=None,
                        help="draw on this map's paper instead of its own")
    parser.add_argument("--yaw", type=float, default=0.6)
    parser.add_argument("--tilt", type=float, default=0.95)

    main(parser.parse_args())
