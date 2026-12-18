"""Render every form of the user's map from one export, to look at.

The user-facing map has to be clean, accurate and nice to look at, so this
draws each form straight from an export (tools/export_map.py) and writes a
PNG. Looking at them is the test: a number cannot say whether a floor plan
reads as a floor plan.

    python tools/render_check.py                       # the newest export
    python tools/render_check.py --map viewer/data/my_apartment_full
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Ink, on paper. The plan is drawn light because that is how a floor plan is
# read; the 3D forms stay dark, because a point cloud on white looks ill.
PAPER = (247, 247, 245)
INK = (28, 30, 34)
STAGE = (18, 20, 24)

PALETTE = [
    (214, 158, 107), (107, 158, 214), (158, 199, 133), (158, 133, 204),
    (117, 199, 204), (204, 168, 117), (189, 133, 158), (143, 184, 112),
]


def load(where):
    """An export: its map.json and every layer it wrote."""
    fields = json.loads((where / "map.json").read_text())
    rows, cols = fields["grid"]["rows"], fields["grid"]["cols"]
    layers = {}

    for name in ("rolling", "solid", "walls", "rooms"):
        path = where / f"{name}.u8"

        if path.exists():
            layers[name] = np.frombuffer(path.read_bytes(), np.uint8).reshape(rows, cols)

    points = where / "points.f32"

    if points.exists():
        layers["points"] = np.frombuffer(points.read_bytes(), np.float32).reshape(-1, 3)
        layers["colours"] = np.frombuffer(
            (where / "colours.u8").read_bytes(), np.uint8).reshape(-1, 3)
        layers["flags"] = np.frombuffer((where / "flags.u8").read_bytes(), np.uint8)

    return fields, layers


class Sheet:
    """A picture in world metres: draw in metres, it lands on pixels."""

    def __init__(self, fields, pixels_per_metre=60, margin=0.6, paper=PAPER):
        grid = fields["grid"]
        self.origin = np.array(grid["origin"], dtype=np.float64)
        self.resolution = grid["resolution"]
        self.scale = pixels_per_metre
        self.margin = margin

        width = grid["cols"] * self.resolution + 2 * margin
        height = grid["rows"] * self.resolution + 2 * margin
        self.size = (int(height * self.scale), int(width * self.scale))
        self.image = np.full((*self.size, 3), paper, np.uint8)

    def at(self, xy):
        """World (x, y) to pixel (col, row). y is up in the world."""
        points = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        cols = (points[:, 0] - self.origin[0] + self.margin) * self.scale
        rows = self.size[0] - (points[:, 1] - self.origin[1] + self.margin) * self.scale
        return np.stack([cols, rows], axis=1).round().astype(np.int32)

    def polygon(self, points, colour, fill=True, thickness=1):
        at = self.at(points)

        if fill:
            cv2.fillPoly(self.image, [at], colour, cv2.LINE_AA)
        else:
            cv2.polylines(self.image, [at], True, colour, thickness, cv2.LINE_AA)

    def line(self, a, b, colour, thickness=1):
        (x0, y0), (x1, y1) = self.at([a, b])
        cv2.line(self.image, (x0, y0), (x1, y1), colour, thickness, cv2.LINE_AA)

    def text(self, xy, words, colour=INK, size=0.42, weight=1):
        (col, row) = self.at(xy)[0]
        (w, h), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, weight)
        cv2.putText(self.image, words, (int(col - w / 2), int(row + h / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)

    def save(self, path):
        cv2.imwrite(str(path), self.image[:, :, ::-1])
        return path


# ---------------------------------------------------------------------------
# The flat forms
# ---------------------------------------------------------------------------

def plan(fields, layers, out):
    """Architectural 2D: walls, room boundaries, measurements."""
    sheet = Sheet(fields, 70)

    for i, room in enumerate(fields["rooms"]):
        for shape in room["polygons"]:
            sheet.polygon(shape, (236, 238, 240))

    # The FITTED walls, drawn at a wall's thickness, are the plan. The raw
    # cells they came from are drawn in 2_rooms.png instead.
    for a, b in fields["walls"].get("segments", []):
        sheet.line(a, b, INK, max(2, int(0.1 * sheet.scale)))

    for room in fields["rooms"]:
        for shape in room["polygons"]:
            sheet.polygon(shape, (120, 124, 130), fill=False)

        sheet.text(room["centre"], room["name"], INK, 0.5, 1)
        sheet.text(
            [room["centre"][0], room["centre"][1] - 0.38],
            f"{room['length']:.1f} x {room['width']:.1f} m   {room['area']:.0f} m2",
            (90, 94, 100), 0.38,
        )

    for door in fields["doors"]:
        sheet.text(door["xy"], f"{door['width']:.1f} m", (196, 128, 40), 0.36)

    return sheet.save(out / "1_plan.png")


def rooms(fields, layers, out):
    """Simplified 2D: the robot-vacuum picture."""
    sheet = Sheet(fields, 70, paper=STAGE)

    for i, room in enumerate(fields["rooms"]):
        colour = PALETTE[i % len(PALETTE)]

        for shape in room["polygons"]:
            sheet.polygon(shape, colour)

    for outline in fields["walls"]["outlines"]:
        sheet.polygon(outline, (238, 240, 243))

    for room in fields["rooms"]:
        sheet.text(room["centre"], room["name"], (20, 22, 26), 0.5, 2)

    return sheet.save(out / "2_rooms.png")


def occupancy(fields, layers, out):
    """What the drone believes: unknown, free, solid."""
    grid = layers.get("rolling")

    if grid is None:
        return None

    colours = np.array([[20, 22, 26], [58, 84, 120], [214, 219, 226]], np.uint8)
    picture = colours[np.clip(grid, 0, 2)]
    picture = np.flipud(picture)
    big = cv2.resize(picture, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    return cv2.imwrite(str(out / "3_occupancy.png"), big[:, :, ::-1]) and out / "3_occupancy.png"


def walls_only(fields, layers, out):
    """The wall-high layer alone: what the floor plan is cut from."""
    walls = layers.get("walls")

    if walls is None:
        return None

    picture = np.where(walls[:, :, None] > 0, np.uint8(28), np.uint8(247))
    picture = np.repeat(picture, 3, axis=2)
    big = cv2.resize(np.flipud(picture), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    return cv2.imwrite(str(out / "4_walls.png"), big) and out / "4_walls.png"


# ---------------------------------------------------------------------------
# The 3D forms
# ---------------------------------------------------------------------------

def project(points, yaw, tilt, centre, scale, size, flip=True):
    """Points to pixels, straight down the camera. Orthographic: a plan at
    an angle, which is how a 'dollhouse' view is drawn."""
    rel = points - centre
    cos, sin = np.cos(yaw), np.sin(yaw)
    x = cos * rel[:, 0] - sin * rel[:, 1]
    y = sin * rel[:, 0] + cos * rel[:, 1]
    z = rel[:, 2]

    ct, st = np.cos(tilt), np.sin(tilt)
    screen_x = x
    screen_y = y * ct + z * st          # up the screen
    depth = y * st - z * ct             # away from the camera

    cols = (screen_x * scale + size[1] / 2).round().astype(np.int32)
    rows = ((-screen_y if flip else screen_y) * scale + size[0] / 2).round().astype(np.int32)

    return cols, rows, depth


def cloud(fields, layers, out, name, yaw, tilt, grey=False, hide_ceiling=True):
    """The replica's points, drawn far-to-near so the near ones win."""
    if "points" not in layers:
        return None

    points = layers["points"]
    colours = layers["colours"].astype(np.float32)
    keep = np.ones(len(points), bool)

    if hide_ceiling:
        keep &= layers["flags"] == 0

    points, colours = points[keep], colours[keep]

    if grey:
        level = colours @ np.array([0.299, 0.587, 0.114], np.float32)
        colours = np.repeat((110 + 0.45 * level)[:, None], 3, axis=1)

    size = (1100, 1500)
    centre = points.mean(axis=0)
    span = np.percentile(points[:, :2], [1, 99], axis=0)
    scale = 0.82 * min(size[1] / max(span[1, 0] - span[0, 0], 1),
                       size[0] / max(span[1, 1] - span[0, 1], 1))

    cols, rows, depth = project(points, yaw, tilt, centre, scale, size)

    order = np.argsort(-depth)
    cols, rows, colours, depth = cols[order], rows[order], colours[order], depth[order]

    inside = (cols >= 0) & (cols < size[1]) & (rows >= 0) & (rows < size[0])
    cols, rows, colours, depth = cols[inside], rows[inside], colours[inside], depth[inside]

    # Far points fade into the background, which is what gives a flat cloud
    # of points any sense of depth at all.
    far = np.percentile(depth, 97) if len(depth) else 1.0
    near = np.percentile(depth, 3) if len(depth) else 0.0
    fade = np.clip((depth - near) / max(far - near, 1e-3), 0, 1)[:, None] * 0.55
    shaded = colours * (1 - fade) + np.array(STAGE, np.float32) * fade

    picture = np.full((*size, 3), STAGE, np.uint8)

    # Each point is a 2x2 block: a 5 cm cube is about that on screen here,
    # and single pixels read as noise.
    for dr in (0, 1):
        for dc in (0, 1):
            r = np.clip(rows + dr, 0, size[0] - 1)
            c = np.clip(cols + dc, 0, size[1] - 1)
            picture[r, c] = shaded.astype(np.uint8)

    cv2.imwrite(str(out / name), picture[:, :, ::-1])
    return out / name


# Furniture by family, so a plan reads at a glance: you should be able to
# find the beds without reading a word.
FAMILY = {
    "seating": ((122, 152, 196), ("sofa", "chair", "stool", "bench", "armchair", "couch")),
    "bed": ((146, 170, 214), ("bed", "mattress", "crib")),
    "table": ((206, 176, 124), ("table", "desk", "counter", "nightstand")),
    "storage": ((186, 168, 140), ("cabinet", "shelves", "wardrobe", "chest_of_drawers",
                                  "bookshelf", "dresser", "drawer")),
    "appliance": ((150, 152, 158), ("fridge", "refrigerator", "oven", "stove", "washer",
                                    "dryer", "dishwasher", "microwave", "tv", "monitor")),
    "bath": ((168, 198, 204), ("toilet", "sink", "bathtub", "shower", "basin")),
    "floor": ((198, 192, 182), ("carpet", "rug", "mat")),
}

OTHER = (176, 178, 182)


def family(category):
    for colour, words in FAMILY.values():
        if any(word in category for word in words):
            return colour

    return OTHER


def simple_plan(fields, out):
    """Simplified 2D: rooms named, furniture as simple shapes."""
    sheet = Sheet(fields, 36)

    inside = [room for room in fields["rooms"] if not room.get("outdoors")]

    for room in inside:
        for shape in room["polygons"]:
            sheet.polygon(shape, (233, 233, 231))

    for room in inside:
        for shape in room["polygons"]:
            sheet.polygon(shape, (58, 66, 92), fill=False, thickness=4)

    # Carpets first: everything else stands on them.
    things = sorted(fields.get("objects", []),
                    key=lambda t: 0 if family(t["category"]) == FAMILY["floor"][0] else 1)

    for thing in things:
        colour = family(thing["category"])
        sheet.polygon(thing["polygon"], colour)
        sheet.polygon(thing["polygon"], tuple(int(c * 0.7) for c in colour),
                      fill=False, thickness=1)

    for room in inside:
        name = room["name"].split(".")[0].replace("_", " ")
        sheet.text(room["centre"], name.title(), (32, 36, 48), 0.5, 2)
        sheet.text([room["centre"][0], room["centre"][1] - 0.55],
                   f"{room['length']:.1f} x {room['width']:.1f} m   {room['area']:.0f} m2",
                   (96, 102, 116), 0.38)

    return sheet.save(out / "8_simple_plan.png")


def semantic_3d(fields, out, yaw=0.6, tilt=0.95):
    """Semantic 3D: every object as a labelled box, as a scanner shows it."""
    things = fields.get("objects", [])

    if not things:
        return None

    size = (1200, 1700)
    centres = np.array([[t["centre"][0], t["centre"][1], t["base"]] for t in things])
    middle = centres.mean(axis=0)
    span = np.percentile(centres[:, :2], [2, 98], axis=0)
    scale = 0.74 * min(size[1] / max(span[1, 0] - span[0, 0], 1),
                       size[0] / max(span[1, 1] - span[0, 1], 1))

    picture = np.full((*size, 3), STAGE, np.uint8)
    order = []

    for thing in things:
        cx, cy = thing["centre"]
        sx, sy, sz = thing["size"]
        angle = math.radians(thing["angle"])
        cos, sin = math.cos(angle), math.sin(angle)
        base = thing["base"]

        corners = []

        for ox, oy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x = cx + cos * ox * sx / 2 - sin * oy * sy / 2
            y = cy + sin * ox * sx / 2 + cos * oy * sy / 2
            corners.append((x, y))

        box = np.array([[x, y, base] for x, y in corners]
                       + [[x, y, base + sz] for x, y in corners])
        cols, rows, depth = project(box, yaw, tilt, middle, scale, size)
        order.append((float(depth.mean()), thing, cols, rows))

    for _, thing, cols, rows in sorted(order, key=lambda item: -item[0]):
        colour = tuple(int(c) for c in family(thing["category"]))
        points = np.stack([cols, rows], axis=1)

        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0),
                     (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(picture, tuple(points[a]), tuple(points[b]), colour, 1, cv2.LINE_AA)

        if max(thing["size"][:2]) >= 0.6:
            label = thing["category"].replace("_", " ")
            top = points[4:].mean(axis=0).astype(int)
            cv2.putText(picture, label, (int(top[0] - 18), int(top[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (236, 238, 242), 1, cv2.LINE_AA)

    cv2.imwrite(str(out / "9_semantic_3d.png"), picture[:, :, ::-1])
    return out / "9_semantic_3d.png"


def main(args):
    where = Path(args.map) if args.map else sorted(
        (PROJECT_ROOT / "viewer" / "data").glob("*/map.json"),
        key=lambda p: p.stat().st_mtime)[-1].parent

    fields, layers = load(where)
    out = PROJECT_ROOT / "outputs" / "viewer_check"
    out.mkdir(parents=True, exist_ok=True)

    print(f"{where.name}: {len(fields['rooms'])} rooms, "
          f"{fields['stats'].get('free_m2')} m2 floor, "
          f"{fields['points']['count']:,} points, ceiling {fields['ceiling_height']} m")

    made = [
        plan(fields, layers, out),
        rooms(fields, layers, out),
        occupancy(fields, layers, out),
        walls_only(fields, layers, out),
        cloud(fields, layers, out, "5_photoreal.png", yaw=0.6, tilt=0.95),
        cloud(fields, layers, out, "6_voxel_grey.png", yaw=0.6, tilt=0.95, grey=True),
        cloud(fields, layers, out, "7_photoreal_top.png", yaw=0.0, tilt=1.57),
    ]

    if fields.get("objects"):
        made += [simple_plan(fields, out), semantic_3d(fields, out)]

    for path in made:
        if path:
            print(f"  {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", help="an export folder (default: the newest)")

    main(parser.parse_args())
