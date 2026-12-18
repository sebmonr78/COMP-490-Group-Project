"""The house plan, built from the house's OWN meshes.

The plan called itself ground truth while drawing every piece of furniture
as an upright cuboid with a yaw. That is why a wall-mounted television
appears to stand inside the wall at an angle: the box is not the
television, it is a box drawn round where one is, and a box drawn round a
thin screen on a slanted bracket reaches into the wall behind it.

Nothing had to be invented to fix this. The scene file names a real mesh, a
real position, a real turn and a real scale for all 417 things in the
house, and names the building itself as a stage mesh. Those are the
triangles Habitat renders -- the actual house, not a description of it. So
the plan stops modelling and starts SHOWING.

Colour is taken a VERTEX at a time, through each part's own texture and its
own UVs. Flattening a GLB to one mesh first, which is the easy way to load
one, throws every material in the house into a single average -- and the
average of a house is a dark grey, which is why the first attempt came out
as black slabs. So each part of each file is kept apart, coloured, and only
then simplified; Open3D carries the colours through the decimation.

    python tools/truth_mesh.py --map viewer/data/102816036_truth \\
        --out web/data/house

Writes real.bin, simple.bin and ceiling.bin in the viewer's format:
count * 3 float32 places, then count * 3 uint8 colours, three in a row
making a triangle.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA = Path.home() / "habitat-data/versioned_data/hssd-hab"

THINGS_BUDGET = 420_000   # triangles for the furniture, all 417 of it
STAGE_BUDGET = 200_000    # triangles for the building itself
LEAST = 80                # no object is decimated below this
SMALLEST = 12             # nor any single part of one below this
NAMED = 1.20              # metres: further than this from a listed thing
                          # and we do not claim to know what it is
STEP = 0.05               # metres per cell of the which-room raster
CEILING = 0.30            # a triangle this far under the room top is roof
GARISH = 0.60             # a colour this far from grey is suspect ...
QUIET = 0.30              # ... but only on a part that is otherwise plain
PLAIN = np.array([176.0, 171.0, 164.0])


#  The simplified view: colour by WHAT A THING IS, not what it looks like.
#  Real colour tells you this house is beige. Category colour tells you
#  where the beds are, and that every bathroom is a bathroom -- which is
#  the thing a map is for. Anything without a category falls back to a
#  colour made from its own name, so two shelves always match and no two
#  categories collide by accident.
KINDS = {
    "bed": (104, 142, 214), "couch": (92, 170, 150), "chair": (238, 172, 92),
    "stool": (238, 172, 92), "bench": (214, 150, 96), "table": (196, 132, 76),
    "cabinet": (176, 126, 196), "wardrobe": (150, 112, 190),
    "chest_of_drawers": (160, 120, 186), "shelves": (120, 168, 200),
    "carpet": (168, 176, 120), "tv": (86, 96, 120), "picture": (210, 196, 128),
    "toilet": (108, 196, 206), "sink": (108, 196, 206), "bathtub": (108, 196, 206),
    "lamp": (236, 216, 128), "plant": (110, 184, 110), "door": (190, 170, 150),
    "window": (170, 200, 220), "balconies & rails": (150, 150, 158),
    "shoe racks": (120, 168, 200), "car": (128, 132, 140),
}

ROOMS = {
    "bedroom": (72, 92, 148), "bathroom": (60, 128, 140),
    "kitchen": (150, 112, 60), "dining room": (138, 96, 76),
    "familyroom": (92, 112, 86), "livingroom": (92, 112, 86),
    "office": (112, 88, 128), "closet": (108, 104, 120),
    "laundryroom": (84, 116, 128), "hallway": (104, 100, 96),
    "classroom": (118, 100, 80), "garage": (86, 86, 92),
    "entryway": (104, 100, 96), "stairs": (96, 94, 104),
}

OTHER = (150, 148, 144)


def made_up(word):
    """A steady colour for a name nobody gave us a colour for."""
    seed = abs(hash(str(word))) % 360
    hue = seed / 60.0
    span = int(hue)
    rise = hue - span
    a, b, c = 110, 110 + int(120 * rise), 230 - int(120 * rise)

    return [(c, b, a), (b, c, a), (a, c, b),
            (a, b, c), (b, a, c), (c, a, b)][span % 6]


def tint_for(category):
    plain = str(category or "").strip().lower()

    if plain in KINDS:
        return np.array(KINDS[plain], float)

    for word, colour in KINDS.items():               # "double bed" is a bed
        if word in plain:
            return np.array(colour, float)

    return np.array(made_up(plain) if plain else OTHER, float)


def room_tint(name):
    plain = str(name or "").split(".")[0].strip().lower()

    return np.array(ROOMS.get(plain, made_up(plain) if plain else OTHER), float)


def turn_of(quaternion):
    """A (w, x, y, z) quaternion as a 3x3 rotation."""
    w, x, y, z = [float(v) for v in quaternion]
    n = (w * w + x * x + y * y + z * z) ** 0.5

    if n < 1e-9:
        return np.eye(3)

    w, x, y, z = w / n, x / n, y / n, z / n

    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def unseamed(tints):
    """Drop the handful of vertices that sampled the atlas, not the texture.

    A vertex sitting on a texture seam has two UVs and gets whichever one
    the file stored; land in the unused space between islands and you read
    the filler colour, which is usually a fully saturated magenta or green.
    It shows up as neon slivers along the edges of otherwise plain
    furniture. The giveaway is a loud colour on a part that is otherwise
    quiet, so only those are pulled back to the part's own middle -- a
    genuinely colourful part (books, bedding) is left exactly as it is.
    """
    t = np.asarray(tints, np.float64)
    high, low = t.max(axis=1), t.min(axis=1)
    loud = (high - low) / np.maximum(high, 1.0)

    if np.median(loud) > QUIET:
        return t                               # the part really is colourful

    odd = loud > GARISH

    if odd.any() and not odd.all():
        t = t.copy()
        t[odd] = np.median(t[~odd], axis=0)

    return t


def dominant(pixels):
    """The colour a person would say the thing IS.

    An average is not that. Average a blue chair with white piping, grey
    shadow in the folds and a brown leg and you get a muddy beige -- which
    is why the whole house came out the colour of porridge when every part
    was given its texture's mean. The colour that MOST of the thing is
    stays blue. So the pixels are dropped into coarse bins, the fullest
    bin wins, and its own pixels are averaged to get the exact shade.
    """
    flat = np.asarray(pixels, np.float64).reshape(-1, 3)

    if not len(flat):
        return PLAIN

    bins = np.clip((flat // 32).astype(np.int64), 0, 7)
    key = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
    most = int(np.bincount(key, minlength=512).argmax())

    return flat[key == most].mean(axis=0)


def tints_of(part):
    """A colour for every vertex of one part, through its own texture."""
    many = len(part.vertices)
    visual = getattr(part, "visual", None)

    # One colour per PART, read off its own texture. Sampling the texture
    # per vertex through the UVs was tried first and is wrong here: checked
    # against Habitat's own overhead photograph of this house, beds that
    # are cream in the render came out blue and green. Parts are already
    # fine-grained -- a bed is a frame, a mattress and a cover, each with
    # its own material -- so a colour per part loses the pattern on a rug
    # and keeps everything that says what the thing is.
    # glTF says a surface's colour is its base factor TIMES its texture,
    # and trimesh's main_color is that factor. Hunting for the texture
    # alone, or the factor alone, is what painted this house the colour of
    # porridge: the floor's factor is a blue-grey (117, 133, 172), which is
    # exactly what the simulator's own photograph of the house shows, while
    # its texture is a brown pattern that means nothing without it.
    material = getattr(visual, "material", None)
    base = None

    try:
        main = material.main_color

        if main is not None:
            main = np.asarray(main[:3], np.float64)

            # A material that never set a base colour can arrive as pure
            # black, and a black part reads as a hole rather than a thing.
            # glTF's own default is white, so an unset one is treated as
            # having said nothing at all.
            if main.max() > 6:
                base = main
    except Exception:
        pass

    # The factor on its own, NOT multiplied by the texture. Strictly glTF
    # says the two multiply, and that was tried: it turned the whole house
    # into dark grey, because both are mid-toned and a mid-tone times a
    # mid-tone is nearly black. The factor by itself is what the simulator's
    # photograph of the house actually shows, so that is what is used, and
    # the texture only answers where there is no factor to use.
    if base is None:
        try:
            image = (getattr(material, "baseColorTexture", None)
                     or getattr(material, "image", None))

            if image is not None:
                base = dominant(np.asarray(
                    image.convert("RGB").resize((40, 40)), np.float64))
        except Exception:
            pass

    if base is None:
        base = PLAIN.copy()

    return np.repeat(np.clip(base, 0, 255)[None], many, axis=0)


def coloured_parts(path):
    """Every part of a GLB, placed by its own scene graph and coloured.

    Kept apart on purpose: one file is a cupboard with a wooden carcass,
    metal handles and a glass front, and merging them first would paint the
    lot the average of the three.
    """
    loaded = trimesh.load(path, process=False)
    out = []

    if isinstance(loaded, trimesh.Scene):
        for name, part in loaded.geometry.items():
            if not hasattr(part, "faces") or not len(part.faces):
                continue

            points = np.asarray(part.vertices, np.float64)

            try:
                sits = loaded.graph.get(name)[0]
                points = points @ sits[:3, :3].T + sits[:3, 3]
            except Exception:
                pass

            out.append((points, np.asarray(part.faces, np.int64), tints_of(part)))
    elif hasattr(loaded, "faces") and len(loaded.faces):
        out.append((np.asarray(loaded.vertices, np.float64),
                    np.asarray(loaded.faces, np.int64), tints_of(loaded)))

    return out


def thinner(points, faces, budget):
    """Fewer triangles, same shape. Geometry only -- no colours go in.

    Handing Open3D the colours as well was tried and is what produced the
    rainbow bedding: the objects that came out striped were exactly the big
    ones, which are the only ones large enough to be decimated at all.
    Quadric decimation moves and merges vertices, and what came back for
    the colours was not what went in. So each part is thinned on its own
    and keeps the one colour it had, which cannot be smeared into anything.
    """
    if len(faces) <= budget or budget < 4:
        return points, faces

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(points),
        o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh = mesh.simplify_quadric_decimation(int(budget))

    if len(mesh.triangles) < 4:
        return points, faces

    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def simplified(parts, budget):
    """Every part thinned to its share of the budget, colours untouched."""
    whole = sum(len(f) for _, f, _ in parts) or 1
    points, faces, tints, shift = [], [], [], 0

    for p, f, t in parts:
        share = max(SMALLEST, int(budget * len(f) / whole))
        p, f = thinner(p, f, share)
        points.append(p)
        faces.append(np.asarray(f, np.int64) + shift)
        tints.append(np.repeat(t[:1] if len(t) else PLAIN[None], len(p), axis=0))
        shift += len(p)

    return (np.concatenate(points), np.concatenate(faces),
            np.concatenate(tints))


def write(path, places, tints):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as f:
        f.write(np.ascontiguousarray(places, np.float32).tobytes())
        f.write(np.ascontiguousarray(np.clip(tints, 0, 255), np.uint8).tobytes())

    print(f"  {path.name}: {len(places) // 3:,} triangles, "
          f"{path.stat().st_size / 1e6:.1f} MB")


def main(args):
    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())
    scene_id = args.scene or str(fields.get("scene") or "").split()[0]

    scene = json.loads(
        (DATA / "scenes-uncluttered" / f"{scene_id}.scene_instance.json").read_text())

    from delta import frames as fr                              # noqa: E402

    to_world = fr.W_FROM_H.T                   # points @ to_world

    # ONLY the render meshes. The dataset keeps a collision mesh beside
    # each object -- `x.collider.glb`, and the convex hulls under
    # objects/decomposed -- and folding those into the lookup let them
    # overwrite the real thing. Those files are not the furniture: they are
    # a few dozen convex lumps, each painted a different colour so a person
    # can tell the lumps apart. That is where the rainbow bedding came
    # from, and why those objects were the blocky ones.
    # A collider is never the furniture. Everything else is kept, but a
    # file under objects/decomposed is only used when the name is found
    # nowhere else: a few large objects are genuinely stored there, split
    # into _part_N pieces, while for most it holds convex lumps.
    plain, spare = {}, {}

    for p in DATA.rglob("*.glb"):
        if ".collider" in p.name:
            continue

        (spare if "decomposed" in p.parts else plain)[p.stem] = p

    glbs = {**spare, **plain}
    instances = scene.get("object_instances", [])

    print(f"{scene_id}: {len(instances)} objects, "
          f"origin {scene.get('translation_origin', 'com')!r}")

    # ---- the building itself --------------------------------------------
    stage_name = scene["stage_instance"]["template_name"].split("/")[-1]
    stage_parts = coloured_parts(DATA / "stages" / f"{stage_name}.glb")
    s_pts, s_faces, s_tints = simplified(stage_parts, STAGE_BUDGET)
    print(f"stage: {len(stage_parts)} parts, {len(s_faces):,} triangles")

    stage_places = (s_pts @ to_world)[s_faces].reshape(-1, 3)
    stage_tints = s_tints[s_faces].reshape(-1, 3)

    # ---- the furniture ---------------------------------------------------
    share = max(LEAST, THINGS_BUDGET // max(1, len(instances)))
    cache = {}
    places, tints, kinds = [], [], []
    near = []
    listed = fields.get("objects", [])

    for o in instances:
        name = o["template_name"]

        if name not in cache:
            cache[name] = simplified(coloured_parts(glbs[name]), share)

        points, faces, tint = cache[name]
        points = points * np.asarray(o.get("non_uniform_scale", [1.0, 1.0, 1.0]), float)

        if "rotation" in o:
            points = points @ turn_of(o["rotation"]).T

        world = (points + np.asarray(o["translation"], float)) @ to_world

        # Which thing in the plan is this? The nearest one it stands on top
        # of -- that is where its category comes from for the simple view.
        middle = world.mean(axis=0)
        gap, mine = 9.9, None

        for t in listed:
            far = abs(middle[0] - t["centre"][0]) + abs(middle[1] - t["centre"][1])

            if far < gap:
                gap, mine = far, t

        near.append(gap)

        corners = world[faces].reshape(-1, 3)
        places.append(corners)
        tints.append(tint[faces].reshape(-1, 3))
        kinds.append(np.repeat(
            (tint_for(mine["category"]) if mine and gap < NAMED else np.array(OTHER, float))[None],
            len(corners), axis=0))

    near = np.array(near)
    print(f"placed {len(instances)} objects; "
          f"{(near < 0.5).sum()} sit within 50 cm of a box the simulator "
          f"reported, median gap {np.median(near)*100:.0f} cm")

    # ---- which room is each piece of the building in? ---------------------
    # Rasterise the room shapes once and look the triangles up. A wall sits
    # BETWEEN two rooms and so belongs to neither; it takes the nearest
    # room's colour, which is what makes a bathroom read as a bathroom.
    rooms = [r for r in fields["rooms"] if not r.get("outdoors")]
    top = float(np.median([r.get("height") or 2.6 for r in rooms]))

    edge = np.array([p for r in rooms for p in r["polygons"][0]], float)
    low, high = edge.min(axis=0) - 1.0, edge.max(axis=0) + 1.0
    shape = (int((high[1] - low[1]) / STEP) + 1, int((high[0] - low[0]) / STEP) + 1)

    label = np.zeros(shape, np.int32)

    for n, room in enumerate(rooms, start=1):
        loop = np.round((np.array(room["polygons"][0], float) - low) / STEP)
        cv2.fillPoly(label, [loop.astype(np.int32)], int(n))

    _, nearest = cv2.distanceTransformWithLabels(
        (label == 0).astype(np.uint8), cv2.DIST_L2, 3,
        labelType=cv2.DIST_LABEL_PIXEL)
    seed = np.zeros(int(nearest.max()) + 1, np.int32)
    ys, xs = np.nonzero(label)
    seed[nearest[ys, xs]] = label[ys, xs]
    whose = seed[nearest]

    shades = np.stack([room_tint(r.get("name")) for r in rooms])
    shades = np.concatenate([np.array([OTHER], float), shades])

    middles = stage_places.reshape(-1, 3, 3).mean(axis=1)
    col = np.clip(((middles[:, 0] - low[0]) / STEP).astype(np.int64), 0, shape[1] - 1)
    row = np.clip(((middles[:, 1] - low[1]) / STEP).astype(np.int64), 0, shape[0] - 1)
    stage_kinds = np.repeat(shades[whose[row, col]], 3, axis=0)

    # The floor reads better a shade down from the walls above it.
    flat = np.repeat(middles[:, 2] < 0.12, 3)
    stage_kinds[flat] *= 0.72

    # ---- roof off ---------------------------------------------------------
    all_pts = np.concatenate([stage_places] + places)
    all_tint = np.concatenate([stage_tints] + tints)
    all_kind = np.concatenate([stage_kinds] + kinds)

    roof = np.repeat(all_pts[:, 2].reshape(-1, 3).min(axis=1) > top - CEILING, 3)

    out = Path(args.out)
    write(out / "real.bin", all_pts[~roof], all_tint[~roof])
    write(out / "simple.bin", all_pts[~roof], all_kind[~roof])
    write(out / "ceiling.bin", all_pts[roof], all_tint[roof])

    named = int((np.array(near) < NAMED).sum())
    print(f"simplified: {named} of {len(instances)} objects coloured by "
          f"category, {len(rooms)} rooms by type")

    (out / "truth_mesh.json").write_text(json.dumps({
        "source": "the dataset's own meshes",
        "scene": scene_id, "objects": len(instances),
        "unique_meshes": len(cache), "ceiling_at": round(top, 2),
        "median_gap_cm": round(float(np.median(near)) * 100, 1),
    }, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="viewer/data/102816036_truth")
    parser.add_argument("--out", default="web/data/house")
    parser.add_argument("--scene", default=None)

    main(parser.parse_args())
