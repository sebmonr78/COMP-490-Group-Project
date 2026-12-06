"""The House lab's world side: the house as the SIMULATOR has it, to change.

This is the examiner's side, never the brain's: it reads HSSD's own scene
file to show the furniture where it really stands, and writes a new version
of the house with furniture taken out, put in, moved or turned -- what a
person would do at home between two flights. The drone is never told; it
finds out by flying.

    plan SCENE              the walls from above (the house's own stage), its
                            rooms as HSSD outlines them -> web/data/lab/SCENE/plan.png + plan.json
    objects SCENE [VERSION] every piece of furniture: name, kind, footprint,
                            height -> web/data/lab/SCENE/objects[__VERSION].json
    catalogue               furniture that can be put in: every piece of the
                            kinds people move, from the lab's houses -> web/data/lab/catalogue.json
    save SCENE EDIT.json    a new version from the editor's list -> its
                            scene file (scenes-uncluttered/SCENE__VERSION.scene_instance.json)

Plan metres: x = Habitat x, y = -Habitat z (as the drone's maps; scan_layout.start_spot).
Rotations in the scene file are [w, x, y, z]; an object's origin is the
bottom middle of its box (HSSD's own), its size objects.csv's aligned.dims.
"""

import argparse
import csv
import datetime
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "habitat-data/versioned_data/hssd-hab"
WEB = Path(__file__).resolve().parents[1] / "web" / "data" / "lab"
HOUSES = ["102816852", "103997424_171030444", "103997895_171031182"]
PIXEL = 0.025        # m: the plan picture's pixel
EDGE = 0.6           # m of paper round the house
SMALL = 0.06         # m2: footprints under this are small things (cups, frames), drawn faint

# HSSD's categories -> the viewer's ten kinds (things.js), for colour.
KIND = {"bed": "bed", "couch": "sofa", "chair": "chair", "stool": "chair", "table": "table", "tv": "television",
        "fridge": "refrigerator", "toilet": "toilet", "bathtub": "bath", "shower": "bath", "sink": "sink",
        "door": "door"}
# What a person moves about: the catalogue's kinds.
MOVABLE = {"bed", "couch", "chair", "stool", "table", "tv", "fridge", "toilet", "bathtub", "sink", "cabinet",
           "chest_of_drawers", "potted_plant", "shelves", "wardrobe", "bench", "floor_lamp", "washer_dryer",
           "trashcan", "piano.n.01"}


def rows():
    return {r["id"]: r for r in csv.DictReader(open(ROOT / "semantics/objects.csv"))}


def category(row):
    return (row.get("main_category") or row.get("wnsynsetkey") or "thing").split(",")[0]


def scene_file(scene, version=""):
    return ROOT / "scenes-uncluttered" / (f"{scene}__{version}" if version else scene)


def read_scene(scene, version=""):
    return json.loads(Path(f"{scene_file(scene, version)}.scene_instance.json").read_text())


def turn_of(q):
    """Rotation matrix of a [w, x, y, z] quaternion."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def times(a, b):
    """Quaternion a then b... as b * a, both [w, x, y, z]."""
    w1, x1, y1, z1 = b
    w2, x2, y2, z2 = a
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def about_up(degrees):
    """A turn about Habitat's up (+y): anticlockwise on the plan."""
    half = math.radians(degrees) / 2

    return [math.cos(half), 0.0, math.sin(half), 0.0]


def dims(row):
    try:
        return np.array([float(v) for v in row["aligned.dims"].split(",")])
    except (KeyError, ValueError):
        return np.array([0.3, 0.3, 0.3])


def footprint(instance, row):
    """The object's box from above, in plan metres, and its top's height."""
    size = dims(row) * np.array(instance.get("non_uniform_scale", [1, 1, 1]), float)
    sx, sy, sz = size / 2
    box = np.array([[x, y, z] for x in (-sx, sx) for y in (0, 2 * sy) for z in (-sz, sz)])
    spun = box @ turn_of(instance.get("rotation", [1, 0, 0, 0])).T + np.array(instance["translation"], float)
    flat = np.c_[spun[:, 0], -spun[:, 2]].astype(np.float32)
    corners = cv2.boxPoints(cv2.minAreaRect(flat))

    return np.round(corners, 3).tolist(), round(float(spun[:, 1].max()), 2), round(float(spun[:, 1].min()), 2)


def objects(scene, version="", table=None):
    table = table or rows()
    out = []

    for i, inst in enumerate(read_scene(scene, version)["object_instances"]):
        row = table.get(inst["template_name"], {})
        corners, top, bottom = footprint(inst, row)
        cat = category(row)
        area = cv2.contourArea(np.array(corners, np.float32))
        out.append({"i": i, "template": inst["template_name"], "name": row.get("name", "?")[:60],
                    "category": cat, "kind": KIND.get(cat, ""), "x": round(inst["translation"][0], 3),
                    "y": round(-inst["translation"][2], 3), "corners": corners, "top": top, "bottom": bottom,
                    "small": bool(area < SMALL), "turn": 0, "yaw": yaw_of(inst.get("rotation", [1, 0, 0, 0])),
                    "sprite": sprite_key(inst)})

    return out


def plan(scene):
    """The house's walls from above, from its own stage mesh."""
    import trimesh

    mesh = trimesh.load(ROOT / "stages" / f"{scene}.glb", force="mesh")
    xyz, _ = trimesh.sample.sample_surface(mesh, 1_500_000)
    floor = float(np.percentile(xyz[:, 1], 5))
    x, y, up = xyz[:, 0], -xyz[:, 2], xyz[:, 1] - floor
    inside = up < 2.4
    low = np.array([x[inside].min(), y[inside].min()]) - EDGE
    high = np.array([x[inside].max(), y[inside].max()]) + EDGE
    w, h = (np.ceil((high - low) / PIXEL)).astype(int)
    col = ((x - low[0]) / PIXEL).astype(int)
    row = (h - 1 - (y - low[1]) / PIXEL).astype(int)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    picture = np.full((h, w, 3), 246, np.uint8)
    floor_cells = ok & (up < 0.05)
    wall_cells = ok & (up > 0.4) & (up < 2.0)
    picture[row[floor_cells], col[floor_cells]] = (232, 229, 224)
    walls = np.zeros((h, w), np.uint8)
    walls[row[wall_cells], col[wall_cells]] = 1
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    picture = cv2.morphologyEx(picture, cv2.MORPH_ERODE, np.ones((2, 2), np.uint8))
    picture[walls > 0] = (60, 60, 64)
    rooms = []

    for region in json.loads((ROOT / "semantics/scenes" / f"{scene}.semantic_config.json").read_text()).get(
            "region_annotations", []):
        loop = np.array(region["poly_loop"], float)
        if len(loop) >= 3:
            rooms.append({"name": region.get("label", "room"), "outline": np.round(np.c_[loop[:, 0], -loop[:, 2]], 3).tolist()})

    folder = WEB / scene
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "plan.png"), picture)
    (folder / "plan.json").write_text(json.dumps({"scene": scene, "low": low.round(3).tolist(), "pixel": PIXEL,
                                                  "size": [int(w), int(h)], "floor": round(floor, 3), "rooms": rooms}))
    print(f"plan {scene}: {w} x {h} px, {len(rooms)} rooms")


# What can be put in: three big pieces the drone's object finder knows
# (bed, sofa, table), all from the lab's own houses so their pictures exist.
PICKS = ["43515f36c795743f118fa52fbdf4f43ff0605c38",    # Copenhagen bed, 1.96 x 2.2 m
         "809aa90d72a9aa73fadef388620c7ca3668f9d00",    # Presley 2-seater sofa, 1.82 x 1.07 m
         "406dc5c9cf5499f0e865f41a7a18f8a2acc1a5b4"]    # Wagner round dining table, 1.37 m across


def catalogue():
    table = rows()
    out = []

    for t in PICKS:
        row = table.get(t, {})
        cat = category(row)
        d = dims(row)
        out.append({"template": t, "name": row.get("name", "?")[:60], "category": cat, "kind": KIND.get(cat, ""),
                    "size": [round(float(d[0]), 2), round(float(d[2]), 2)], "height": round(float(d[1]), 2),
                    "sprite": t})

    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "catalogue.json").write_text(json.dumps(out))
    print(f"catalogue: {len(out)} pieces")


CUT = 2.1            # m above the floor: the camera's near plane, under the ceiling
PIECE = 6.0          # m: the square each piece of furniture is photographed in
FAR_AWAY = (300.0, 300.0)   # plan metres: empty ground outside every house


def yaw_of(q):
    """The turn about up, in degrees anticlockwise on the plan."""
    r = turn_of(q)

    return round(math.degrees(math.atan2(-r[2, 0], r[0, 0])), 2)


def tilt_of(q):
    """What is left of the rotation once its turn about up is taken off:
    q = about_up(yaw) after tilt. A picture on a wall is modelled lying
    flat and stood up by its tilt; the editor only ever turns about up."""
    t = times(q, about_up(-yaw_of(q)))
    t = [-v for v in t] if t[0] < 0 else t

    return [round(float(v), 3) for v in t]


def sprite_key(inst):
    """One picture per template, per size if a scene stretches it, and per
    tilt if it is not upright as modelled."""
    scale = [round(float(v), 3) for v in inst.get("non_uniform_scale", [1, 1, 1])]
    tilt = tilt_of(inst.get("rotation", [1, 0, 0, 0]))
    key = inst["template_name"]

    if scale != [1, 1, 1]:
        key += f"_s{scale[0]}_{scale[1]}_{scale[2]}"
    if tilt[0] < 0.9998:                   # more than about 2 degrees
        key += f"_t{tilt[1]}_{tilt[2]}_{tilt[3]}"

    return key


def photos(scene, version=""):
    """The house as Habitat draws it, from straight above (examiner's side).

    One orthographic camera looking down, its near plane CUT above the floor
    so the ceiling is never drawn. Three pictures, all in plan.png's frame:
        photo.png  the house with its furniture (to check the editor by)
        bare.png   walls and floors only: the editor's background
        sprites/   every piece of furniture alone, unturned, centred on its
                   origin, so the editor draws it wherever it is put: its
                   colour, and beside it each pixel's height (cm + 1)
    With a VERSION, only photo__VERSION.png: the saved version as Habitat
    loads it, to check the editor's picture of it.
    """
    import habitat_sim
    import magnum as mn
    from habitat_sim.utils.common import quat_from_angle_axis

    p = json.loads((WEB / scene / "plan.json").read_text())
    low, (w, h), pixel, floor = np.array(p["low"]), p["size"], p["pixel"], p["floor"]
    above = floor + CUT + 12.0

    def camera(uuid, kind, cols, rows):
        c = habitat_sim.CameraSensorSpec()
        c.uuid = uuid
        c.sensor_type = kind
        c.sensor_subtype = habitat_sim.SensorSubType.ORTHOGRAPHIC
        c.resolution = [rows, cols]
        c.position = [0.0, 0.0, 0.0]
        # Habitat's ortho_scale is 1 / (the view's width in metres).
        c.ortho_scale = 1.0 / (cols * pixel)
        c.near = 12.0
        c.far = 12.0 + CUT + 1.0
        return c

    side = int(round(PIECE / pixel))
    house = habitat_sim.agent.AgentConfiguration()
    house.sensor_specifications = [camera("house", habitat_sim.SensorType.COLOR, w, h)]
    piece = habitat_sim.agent.AgentConfiguration()
    piece.sensor_specifications = [camera("piece", habitat_sim.SensorType.COLOR, side, side),
                                   camera("solid", habitat_sim.SensorType.DEPTH, side, side)]

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = f"{scene_file(scene, version)}.scene_instance.json"
    backend.scene_dataset_config_file = str(ROOT / "hssd-hab-uncluttered.scene_dataset_config.json")
    backend.enable_physics = True        # the objects can only be moved with it on
    backend.gpu_device_id = -1
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend, [house, piece]))
    down = quat_from_angle_axis(-np.pi / 2, np.array([1.0, 0.0, 0.0]))

    def look(agent, at):
        state = habitat_sim.AgentState()
        state.position = np.array([at[0], above, -at[1]], np.float32)
        state.rotation = down
        sim.get_agent(agent).set_state(state)
        return sim.get_sensor_observations(agent)

    folder = WEB / scene
    # plan.png's pixel (c, r) is the point (low + c * pixel, low + (h - 1 - r) * pixel),
    # so its middle is half a pixel short of half its size.
    middle = low + (np.array([w, h]) - 1) * pixel / 2

    try:
        name = f"photo__{version}.png" if version else "photo.png"
        cv2.imwrite(str(folder / name), cv2.cvtColor(look(0, middle)["house"][:, :, :3], cv2.COLOR_RGB2BGR))
        if version:
            print(f"photos {scene} {version}: {name}")
            return

        # Which loaded object is which instance: its template, nearest place.
        rom = sim.get_rigid_object_manager()
        loaded = [rom.get_object_by_handle(name) for name in rom.get_object_handles()]
        instances = read_scene(scene)["object_instances"]
        theirs = {}

        for i, inst in enumerate(instances):
            same = [o for o in loaded if o.handle.startswith(inst["template_name"]) and o not in theirs.values()]
            where = np.array(inst["translation"], float)
            if same:
                theirs[i] = min(same, key=lambda o: np.linalg.norm(np.array(o.translation) - where))

        for o in loaded:
            o.motion_type = habitat_sim.physics.MotionType.KINEMATIC
            o.translation = [o.translation[0], o.translation[1] - 100.0, o.translation[2]]

        bare = look(0, middle)["house"][:, :, :3]
        cv2.imwrite(str(folder / "bare.png"), cv2.cvtColor(bare, cv2.COLOR_RGB2BGR))

        # The scale, measured rather than trusted: slide 1 m and see.
        moved = look(0, middle + np.array([1.0, 0.0]))["house"][:, :, :3]
        (slid, _), _ = cv2.phaseCorrelate(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY).astype(np.float32),
                                          cv2.cvtColor(moved, cv2.COLOR_RGB2GRAY).astype(np.float32))
        print(f"photos {scene}: {w} x {h} px, 1 m slid {abs(slid):.1f} px (want {1 / pixel:.1f})")

        # An orthographic depth camera does not report metres (Habitat turns
        # its depth buffer into distance as if the camera were a pinhole), but
        # what it reports grows with distance. So calibrate: look at bare floor
        # from known heights and read the depth back through that table.
        biggest = max(p["rooms"], key=lambda r: cv2.contourArea(np.array(r["outline"], np.float32)))
        spot = np.array(biggest["outline"], float).mean(axis=0)
        known, said = [], []

        for drop in np.arange(-0.4, CUT + 0.4, 0.02):        # the floor that far below the cut
            state = habitat_sim.AgentState()
            state.position = np.array([spot[0], floor + drop + 12.0, -spot[1]], np.float32)
            state.rotation = down
            sim.get_agent(1).set_state(state)
            value = float(sim.get_sensor_observations(1)["solid"][side // 2, side // 2])
            if value > 0:
                known.append(CUT - drop)      # what that reading means: height above the floor
                said.append(value)

        said, known = np.array(said), np.array(known)
        order = np.argsort(said)
        said, known = said[order], known[order]
        print(f"  depth calibration: {len(said)} heights, {said[0]:.2f} .. {said[-1]:.2f} reported")

        def height(reading):
            return np.interp(reading, said, known)

        sprites = WEB / "sprites"
        sprites.mkdir(parents=True, exist_ok=True)
        table = json.loads((sprites / "sprites.json").read_text()) if (sprites / "sprites.json").exists() else {}
        done = 0

        for i, o in theirs.items():
            key = sprite_key(instances[i])
            if key in table:
                continue

            ground = o.translation
            o.translation = [FAR_AWAY[0], ground[1] + 100.0, -FAR_AWAY[1]]
            # Unturned (the editor turns it), but tilted as in the scene.
            qw, qx, qy, qz = tilt_of(instances[i].get("rotation", [1, 0, 0, 0]))
            o.rotation = mn.Quaternion(mn.Vector3(qx, qy, qz), qw).normalized()
            seen = look(1, FAR_AWAY)
            o.translation = ground
            colour, solid = seen["piece"], seen["solid"] > 0

            if not solid.any():
                # All of it above the cut (a ceiling light) or hollow from
                # above: Habitat's photo shows nothing there either.
                table[key] = {"none": True}
                continue

            rows, cols = np.nonzero(solid)
            c = side // 2
            half_r = int(max(c - rows.min(), rows.max() + 1 - c)) + 1
            half_c = int(max(c - cols.min(), cols.max() + 1 - c)) + 1
            cut = (slice(max(c - half_r, 0), c + half_r), slice(max(c - half_c, 0), c + half_c))
            # Left half its colour, right half each pixel's height above the
            # floor in cm + 1 (0: nothing there), so the editor can let the
            # higher surface win where two pieces overlap, as the camera does.
            high = np.where(solid, np.clip(np.round(height(seen["solid"]) * 100) + 1, 1, 255), 0)
            both = np.hstack([colour[:, :, :3][cut], np.dstack([high[cut]] * 3)]).astype(np.uint8)
            cv2.imwrite(str(sprites / f"{key}.png"), cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
            table[key] = {"w": int(both.shape[1] // 2), "h": int(both.shape[0]), "pixel": pixel}
            done += 1

        (sprites / "sprites.json").write_text(json.dumps(table))
        print(f"  {len(theirs)} of {len(instances)} pieces found; {done} new pictures, {len(table)} in all")
    finally:
        sim.close()


def save(scene, edit):
    """A new version from the editor's list: every object kept (by its index
    in the version it started from) at its new place and turn, the rest gone,
    and the new ones from the catalogue."""
    base = edit.get("base", "")
    source = read_scene(scene, base)
    old = source["object_instances"]
    floor = json.loads((WEB / scene / "plan.json").read_text())["floor"]
    made = []

    for item in edit["objects"]:
        if "i" in item:
            inst = json.loads(json.dumps(old[item["i"]]))
            inst["translation"] = [float(item["x"]), inst["translation"][1], -float(item["y"])]
            if item.get("turn"):
                inst["rotation"] = times(inst.get("rotation", [1, 0, 0, 0]), about_up(item["turn"]))
        else:
            inst = {"template_name": item["template"], "translation": [float(item["x"]), floor, -float(item["y"])],
                    "rotation": about_up(item.get("turn", 0)), "motion_type": "static"}
        made.append(inst)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    slug = re.sub(r"[^a-z0-9]+", "-", edit.get("name", "edit").lower()).strip("-")[:30] or "edit"
    version = f"{stamp}-{slug}"
    source["object_instances"] = made
    # The rooms and their names stay the house's own (the examiner's).
    # Habitat finds a scene's semantic file by the scene's name, so the
    # version gets a link of its name to the original's (below); naming it
    # here instead makes Habitat look for a tag that does not exist.
    source.pop("semantic_scene_instance", None)
    Path(f"{scene_file(scene, version)}.scene_instance.json").write_text(json.dumps(source, indent=1))
    link = ROOT / "semantics/scenes" / f"{scene}__{version}.semantic_config.json"
    if not link.exists():
        link.symlink_to(f"{scene}.semantic_config.json")
    (WEB / scene / f"objects__{version}.json").write_text(json.dumps(objects(scene, version)))
    print(json.dumps({"version": version, "objects": len(made), "from": len(old)}))

    return version


def main(args):
    if args.what == "plan":
        plan(args.scene)
    elif args.what == "objects":
        folder = WEB / args.scene
        folder.mkdir(parents=True, exist_ok=True)
        name = f"objects__{args.version}.json" if args.version else "objects.json"
        found = objects(args.scene, args.version or "")
        (folder / name).write_text(json.dumps(found))
        print(f"objects {args.scene} {args.version or 'original'}: {len(found)}")
    elif args.what == "catalogue":
        catalogue()
    elif args.what == "photos":
        photos(args.scene, args.version or "")
    elif args.what == "save":
        save(args.scene, json.loads(Path(args.version).read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["plan", "objects", "catalogue", "photos", "save"])
    parser.add_argument("scene", nargs="?")
    parser.add_argument("version", nargs="?", help="objects: the version; save: the editor's EDIT.json")
    main(parser.parse_args())
