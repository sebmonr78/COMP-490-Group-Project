"""The house as it really is: the perfect twin of the user's map.

The scene's own files say where every room and every piece of furniture is,
so this builds the map the drone is TRYING to produce -- rooms with their
real names, furniture as simple shapes with their real categories. Two uses:

    1. a target to look at: this is what "finished" looks like
    2. an answer key: the drone's rooms and objects are scored against it

Nothing here is available to the brain. It is the examiner's copy, in the
sense of delta-goal-and-method: truth may score the map, never build it.

Read from the dataset, no simulator needed:

    scenes-uncluttered/<scene>.scene_instance.json   what is placed where
    semantics/scenes/<scene>.semantic_config.json    the rooms and their names
    semantics/objects.csv                            what each model IS

Written in the same shape as tools/export_map.py, so the same renderer and
the same viewer draw it.

    python tools/truth_layout.py                     # the scene in project.json
    python tools/truth_layout.py --scene 102816036
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from delta.brain import config  # noqa: E402

CELL = 0.05

# Simple shapes, not a parts list: anything whose footprint is smaller than
# this, in metres each way, is a candlestick or a coaster and is left out.
SMALLEST = 0.22

# Rooms the drone could never map from inside the house.
# Outside is outside however the dataset spells it. The first house used
# the long compound labels, so those were the whole list; the second one
# calls its yard plain "outdoor", and a yard counted as a room made the
# house 25 m2 bigger than it is. Matching on the word rather than on the
# exact string is what makes this hold for the next house as well.
OUTDOORS = {"porch/terrace/deck/driveway", "yard", "garage", "outdoor",
            "outdoors", "balcony", "patio", "deck", "terrace", "driveway",
            "garden", "porch"}


def outdoors(label):
    """Is this region outside the house?"""
    word = (label or "").strip().lower()

    if word in OUTDOORS:
        return True

    return any(part in OUTDOORS for part in word.replace("_", "/").split("/"))


def dataset_root(settings):
    """Where hssd-hab lives, from the sim's own config."""
    for guess in (
        Path.home() / "habitat-data" / "scene_datasets" / "hssd-hab",
        PROJECT_ROOT / "data" / "scene_datasets" / "hssd-hab",
    ):
        if guess.exists():
            return guess

    raise SystemExit("Cannot find hssd-hab. Pass --dataset.")


def categories(root):
    """{model id: (category, name)} from the dataset's own table."""
    out = {}
    path = root / "semantics" / "objects.csv"

    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            tags = (row.get("floorplanner-category-tags") or "").split(",")
            synset = (row.get("wnsynsetkey") or "").split(".")[0].replace("_", " ")

            category = (
                row.get("main_category")
                or row.get("super_category")
                or (tags[0] if tags and tags[0] else "")
                or synset
                or "thing"
            )

            dims = row.get("aligned.dims") or row.get("dims") or ""

            try:
                size = [float(v) for v in dims.split(",")] if dims else None
            except ValueError:
                size = None

            out[row["id"]] = (category.strip().lower(), (row.get("name") or "").strip(), size)

    return out


def turn(rotation):
    """A scene rotation (w, x, y, z) as a turn about the up axis, radians.

    Habitat is y-up, so a piece of furniture standing on the floor is only
    ever turned about y; the other parts are ignored on purpose.
    """
    if not rotation or len(rotation) != 4:
        return 0.0

    w, x, y, z = (float(v) for v in rotation)

    return math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))


def footprint(centre, size, angle):
    """The four corners of a box on the floor, in world metres."""
    half_x, half_y = size[0] / 2.0, size[1] / 2.0
    cos, sin = math.cos(angle), math.sin(angle)

    return [
        [round(centre[0] + cos * sx * half_x - sin * sy * half_y, 3),
         round(centre[1] + sin * sx * half_x + cos * sy * half_y, 3)]
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]


def objects(scene_file, table):
    """Every placed thing big enough to draw, with its category and size.

    Habitat's ground plane is x and z, with y up. The map's is x and y, so
    z becomes -y: the plan then reads the same way round as the drone's.
    """
    scene = json.loads(scene_file.read_text())
    found = []

    for instance in scene.get("object_instances", []):
        model = instance.get("template_name", "")
        category, name, size = table.get(model, ("thing", "", None))

        if size is None:
            continue

        scale = instance.get("non_uniform_scale") or [1.0, 1.0, 1.0]
        uniform = float(instance.get("uniform_scale", 1.0) or 1.0)
        extent = [size[i] * float(scale[i]) * uniform for i in range(3)]

        # Habitat's model dims are (x, y up, z); on the plan that is
        # (x, z) across the floor and y for height.
        across = (extent[0], extent[2])
        height = extent[1]

        if max(across) < SMALLEST:
            continue

        where = instance.get("translation") or [0, 0, 0]
        centre = [float(where[0]), -float(where[2])]
        angle = -turn(instance.get("rotation"))

        found.append({
            "category": category,
            "model": name[:60],
            "centre": [round(centre[0], 3), round(centre[1], 3)],
            "size": [round(across[0], 3), round(across[1], 3), round(height, 3)],
            "angle": round(math.degrees(angle), 1),
            "base": round(float(where[1]), 3),
            "polygon": footprint(centre, across, angle),
        })

    return found


def rooms(semantic_file):
    """The scene's own rooms: real names, real boundaries."""
    data = json.loads(semantic_file.read_text())
    found = []

    for i, region in enumerate(data.get("region_annotations", []), start=1):
        loop = [[float(p[0]), -float(p[2])] for p in region["poly_loop"]]
        points = np.array(loop)

        # Shoelace, and the smallest box that fits round it.
        x, y = points[:, 0], points[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

        import cv2  # local: only needed here

        rect = cv2.minAreaRect(points.astype(np.float32))
        side = sorted(rect[1], reverse=True)

        found.append({
            "id": i,
            "name": region.get("name", f"room {i}"),
            "label": region.get("label", ""),
            "named_by": "truth",
            "outdoors": outdoors(region.get("label")),
            "polygons": [[[round(px, 3), round(py, 3)] for px, py in loop]],
            "box": [[round(float(px), 3), round(float(py), 3)] for px, py in cv2.boxPoints(rect)],
            "centre": [round(float(points[:, 0].mean()), 3), round(float(points[:, 1].mean()), 3)],
            "area": round(float(area), 2),
            "length": round(float(side[0]), 2),
            "width": round(float(side[1]), 2),
            "perimeter": round(float(np.sum(np.linalg.norm(
                points - np.roll(points, 1, axis=0), axis=1))), 2),
            "height": round(float(region.get("extrusion_height", 2.8)), 2),
            "angle": round(float(rect[2]), 1),
        })

    return found


def which_room(point, found):
    """The room a point falls in, or None."""
    import cv2

    for room in found:
        loop = np.array(room["polygons"][0], np.float32)

        if cv2.pointPolygonTest(loop, (float(point[0]), float(point[1])), False) >= 0:
            return room

    return None


def main(args):
    settings = config.load()
    root = Path(args.dataset) if args.dataset else dataset_root(settings)

    scene = args.scene or json.loads(
        (PROJECT_ROOT / "config" / "project.json").read_text()).get("scene", "102816036")

    scene_file = root / "scenes-uncluttered" / f"{scene}.scene_instance.json"
    semantic_file = root / "semantics" / "scenes" / f"{scene}.semantic_config.json"

    for path in (scene_file, semantic_file):
        if not path.exists():
            raise SystemExit(f"Missing {path}")

    table = categories(root)
    found_rooms = rooms(semantic_file)
    found_objects = objects(scene_file, table)

    # Put every object in its room, which is what makes a semantic map
    # semantic: "the sofa in the family room", not "a sofa somewhere".
    for thing in found_objects:
        room = which_room(thing["centre"], found_rooms)
        thing["room"] = room["name"] if room else None

    corners = np.array([p for room in found_rooms for p in room["polygons"][0]])
    low, high = corners.min(axis=0) - 1.0, corners.max(axis=0) + 1.0

    kinds = {}

    for thing in found_objects:
        kinds[thing["category"]] = kinds.get(thing["category"], 0) + 1

    document = {
        "name": f"{scene} (truth)",
        "scene": scene,
        "truth": True,
        "grid": {
            "rows": int((high[1] - low[1]) / CELL),
            "cols": int((high[0] - low[0]) / CELL),
            "resolution": CELL,
            "origin": [round(float(low[0]), 3), round(float(low[1]), 3)],
            "codes": {"unknown": 0, "free": 1, "solid": 2},
        },
        "walls": {"outlines": [], "segments": [], "metres": 0.0},
        "rooms": found_rooms,
        "objects": found_objects,
        "doors": [],
        "path": [],
        "points": {"count": 0},
        "ceiling_height": round(
            float(np.median([r["height"] for r in found_rooms])), 2) if found_rooms else None,
        "stats": {
            "rooms": len(found_rooms),
            "indoor_rooms": sum(1 for r in found_rooms if not r["outdoors"]),
            "objects": len(found_objects),
            "categories": len(kinds),
            "floor_m2": round(sum(r["area"] for r in found_rooms if not r["outdoors"]), 1),
        },
        "missing": [],
    }

    out = PROJECT_ROOT / "viewer" / "data" / (args.name or f"{scene}_truth")
    out.mkdir(parents=True, exist_ok=True)
    (out / "map.json").write_text(json.dumps(document, indent=1))

    print(f"{scene}  ->  {out}")
    print(f"  rooms      {document['stats']['rooms']} "
          f"({document['stats']['indoor_rooms']} indoors), "
          f"{document['stats']['floor_m2']} m2")
    print(f"  objects    {len(found_objects)} in {len(kinds)} categories")
    print("  commonest  " + ", ".join(
        f"{name} x{count}" for name, count in sorted(kinds.items(), key=lambda kv: -kv[1])[:8]))
    print("  room names " + ", ".join(sorted({r["name"] for r in found_rooms})[:10]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", help="scene id (default: config/project.json)")
    parser.add_argument("--dataset", help="path to hssd-hab")
    parser.add_argument("--name", help="what to call it in the viewer")

    main(parser.parse_args())
