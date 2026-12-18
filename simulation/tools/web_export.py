"""Pack a map into the small files the web viewer reads.

The viewer has no libraries and no build step, so it is given plain bytes:
triangle soup as float32 positions followed by uint8 colours, points the
same way, and the flat maps as PNGs with the world coordinates needed to
put a ruler on them. One small JSON says what is there.

    python tools/web_export.py --map viewer/data/102816036_truth --name house
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import map_forms  # noqa: E402
import procedural  # noqa: E402

CLOUD = 400_000           # the most points to send to the browser


def write_mesh(mesh, path):
    """Triangle soup: every triangle gets its own three corners, so a wall
    and the sofa against it never share a colour."""
    points = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].reshape(-1, 3)
    colours = (np.asarray(mesh.vertex_colors)[np.asarray(mesh.triangles)]
               .reshape(-1, 3) * 255).astype(np.uint8)

    with open(path, "wb") as handle:
        handle.write(points.astype(np.float32).tobytes())
        handle.write(colours.tobytes())

    return len(points)


def ceilings(rooms):
    """A lid for every room, at that room's own height."""
    model = procedural.Model()

    for room in rooms:
        top = room.get("height") or 2.6
        loop = room["polygons"][0]
        faces = procedural.ear_clip(loop)

        if not faces:
            continue

        model.add([[x, y, top] for x, y in loop],
                  [[c, b, a] for a, b, c in faces], procedural.CEILING)

    return model.mesh()


def spread(mesh, many):
    """How far apart the points sit: the surface they cover, shared out.

    The viewer draws every point that size, so a point is a real patch of
    wall rather than a blob whose size came from nowhere."""
    corners = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)

    return round(math.sqrt(area / max(many, 1)), 4)


def sprinkle(mesh, many):
    """Points over a model, when there is no measured cloud: pick triangles
    by how big they are, then a random spot inside each one."""
    corners = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    tints = np.asarray(mesh.vertex_colors)[np.asarray(mesh.triangles)]

    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    draw = np.random.default_rng(0)
    pick = draw.choice(len(area), many, p=area / area.sum())

    u = draw.random((many, 1))
    v = draw.random((many, 1))
    over = (u + v) > 1                       # fold the far half back inside
    u[over], v[over] = 1 - u[over], 1 - v[over]
    w = 1 - u - v

    spot = (w * a[pick] + u * b[pick] + v * c[pick])
    tint = (w * tints[pick, 0] + u * tints[pick, 1] + v * tints[pick, 2])

    return spot, (np.clip(tint, 0, 1) * 255).astype(np.uint8)


def write_cloud(where, path, fallback=None):
    stored = where / "points.f32"

    if not stored.exists():
        if fallback is None:
            return 0

        points, colours = sprinkle(fallback, CLOUD)
        write_cloud.spacing = spread(fallback, len(points))
        write_cloud.filled = 0.0

        with open(path, "wb") as handle:
            handle.write(points.astype(np.float32).tobytes())
            handle.write(colours.tobytes())

        return len(points)

    points = np.frombuffer(stored.read_bytes(), np.float32).reshape(-1, 3)
    colours = (np.frombuffer((where / "colours.u8").read_bytes(), np.uint8).reshape(-1, 3)
               if (where / "colours.u8").exists()
               else np.full((len(points), 3), 180, np.uint8))

    if len(colours) != len(points):
        colours = np.full((len(points), 3), 180, np.uint8)

    write_cloud.spacing = 0.05            # the grid the drone's map is built on

    # Which of these the drone measured, and which were reasoned from
    # their neighbours (drone_fill.py writes this).
    marks = where / "point_source.u8"
    source = (np.frombuffer(marks.read_bytes(), np.uint8)
              if marks.exists() and marks.stat().st_size == len(points)
              else np.ones(len(points), np.uint8))

    if len(points) > CLOUD:
        taken = np.random.default_rng(0).choice(len(points), CLOUD, replace=False)
        points, colours, source = points[taken], colours[taken], source[taken]

    write_cloud.filled = round(float((source == 2).mean()), 4)

    with open(path, "wb") as handle:
        handle.write(points.astype(np.float32).tobytes())
        handle.write(colours.tobytes())

    return len(points)


def main(args):
    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())
    procedural.measured_outside(fields)
    rooms = map_forms.indoor(fields)
    things = map_forms.things_in(fields, rooms)

    name = args.name or where.name
    out = PROJECT_ROOT / "web" / "data" / name
    out.mkdir(parents=True, exist_ok=True)

    photo = map_forms.Photo(where)

    simple = map_forms.solid_model(fields, rooms, things, photo, real=False).mesh()
    counts = {"simple": write_mesh(simple, out / "simple.bin")}
    real = None

    if photo.picture is not None:
        real = map_forms.solid_model(fields, rooms, things, photo, real=True,
                                     cloud=map_forms.Cloud(where)).mesh()
        counts["real"] = write_mesh(real, out / "real.bin")

    counts["ceiling"] = write_mesh(ceilings(rooms), out / "ceiling.bin")
    write_cloud.spacing = 0.05
    write_cloud.filled = 0.0
    counts["cloud"] = write_cloud(where, out / "cloud.bin",
                                  fallback=real if real is not None else simple)

    pictures = PROJECT_ROOT / "outputs" / "map_forms" / where.name
    flat = []

    for picture in sorted(pictures.glob("*.png")):
        if picture.stem.startswith(("1_", "2_", "3_", "9_")):
            continue                               # those are the 3D forms

        shutil.copy(picture, out / picture.name)
        flat.append(picture.name)

    framing = rooms

    if args.frame:
        other = json.loads((Path(args.frame).expanduser() / "map.json").read_text())
        procedural.measured_outside(other)
        framing = [r for r in other["rooms"] if not r.get("outdoors")]

    corners = np.array([p for room in framing for p in room["polygons"][0]], float)
    low, high = corners.min(axis=0), corners.max(axis=0)

    if fields.get("paper"):
        low, high = np.array(fields["paper"][0], float), np.array(fields["paper"][1], float)

    document = {
        "name": fields.get("name", name),
        "counts": counts,
        "point": write_cloud.spacing,
        "filled": write_cloud.filled,
        "flat": flat,
        "bounds": [low.tolist(), high.tolist()],
        "middle": ((low + high) / 2).tolist(),
        "ceiling": round(float(np.median([r.get("height") or 2.6 for r in rooms])), 2),
        "rooms": [{"name": r["name"].split(".")[0], "centre": r["centre"],
                   "named_by": r.get("named_by"),
                   "area": r["area"], "length": r.get("length"), "width": r.get("width"),
                   "height": r.get("height"), "seen": r.get("seen")}
                  for r in rooms],
        "things": len(things),
        "doors": len(fields.get("doors", [])),
        "help": fields.get("help"),
        "path": fields.get("path", [])[::3],
    }

    (out / "map.json").write_text(json.dumps(document))

    print(f"{name}  ->  {out}")

    for kind, count in counts.items():
        size = (out / f"{kind}.bin").stat().st_size / 1e6 if (out / f"{kind}.bin").exists() else 0
        print(f"  {kind:8s} {count:9,} points   {size:6.1f} MB")

    print(f"  flat maps  {', '.join(flat)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--frame", default=None,
                        help="show the extent of this map instead of its own")
    parser.add_argument("--name")

    main(parser.parse_args())
