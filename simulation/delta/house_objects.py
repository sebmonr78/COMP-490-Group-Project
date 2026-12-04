"""The house's furniture, as the simulator knows it: for the oracle detector,
and for moving furniture between runs.

SIMULATION ONLY. The brain never imports this (tests/test_brain.py checks).

Two jobs:

1. The oracle detector (--objects oracle). HSSD gives most of its furniture a
   class (semantic_id in each object's object_config.json: 1 alarm clock ... 28
   washer dryer). Each frame, `HouseObjects.sightings()` reports the labelled
   objects the left camera can really see -- inside its field of view, within
   range, and with a clear line of sight (a ray from the lens reaches the
   object before anything else) -- as a perfect detector with perfect depth
   would: a label and where the object's centre is in the camera's own axes.
   It is what YOLOE plus depth will give later, without YOLOE's mistakes, so
   the rest -- remembering objects, comparing runs -- can be built and tested
   first. It says nothing about objects the camera cannot see: the brain still
   has to go and look.

2. Rearranging (--rearrange SEED). Two runs of an untouched house have nothing
   to find. `plan_rearrangement()` picks a few pieces of floor-standing
   furniture and moves two, removes one and adds a copy of one somewhere new,
   all chosen by the seed, so a run can be repeated exactly. New spots are on
   the floor, clear of walls and other furniture (the navmesh says how much
   room there is), not under a table, well away from where the piece was and
   from where the drone starts. The navmesh is then rebuilt in memory (the
   saved file is left alone), so the drone drives round the furniture where it
   is now.

   The camera process (rig_process.py) runs a simulator of its own, so it is
   sent the same list of changes and applies them with `apply_ops()`.
"""

import json
import math
from pathlib import Path

import numpy as np

# HSSD's object classes (semantic_id -> name), as in its semantic lexicon.
# Used when the dataset's own lexicon file is not found.
CATEGORIES = {
    1: "alarm clock", 2: "bed", 3: "book", 4: "bottle", 5: "bowl", 6: "chair",
    7: "chest of drawers", 8: "couch", 9: "cushion", 10: "drinkware", 11: "fridge",
    12: "laptop", 13: "microwave", 14: "picture", 15: "plate", 16: "potted plant",
    17: "shelves", 18: "shoes", 19: "sink", 20: "stool", 21: "table", 22: "table lamp",
    23: "toaster", 24: "toilet", 25: "trashcan", 26: "tv", 27: "vase", 28: "washer dryer",
}

# What can be moved between runs: things that stand on the floor and that a
# person does move. Not beds, fridges, toilets or sinks.
MOVABLE = {"chair", "stool", "potted plant", "trashcan", "table", "couch",
           "chest of drawers", "shelves"}

MIN_RANGE = 0.3             # metres: nearer than this a camera sees only a blur of it
SIGHTING_MARGIN = 0.15      # metres: a ray that stops this close to the target hit the target


def load_categories(dataset_root=None):
    """semantic_id -> name, from HSSD's lexicon if it is there, else CATEGORIES."""
    if dataset_root is not None:
        for path in Path(dataset_root).glob("semantics/*lexicon*.json"):
            try:
                data = json.loads(path.read_text())
                classes = data.get("classes", data) if isinstance(data, dict) else data
                found = {int(c["id"]): str(c["name"]).replace("_", " ")
                         for c in classes if int(c.get("id", 0)) > 0}
                if found:
                    return found
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
    return dict(CATEGORIES)


# ---------------------------------------------------------------------
# Seeing (pure numpy: tested without Habitat)
# ---------------------------------------------------------------------

def optical_points(points, lens_position, lens_rotation_wxyz):
    """Habitat-world points in the camera's optical axes (x right, y down, z forward).

    Args:
        points (np.ndarray): (N, 3) Habitat coordinates.
        lens_position: the lens, Habitat coordinates.
        lens_rotation_wxyz: the lens's rotation as Habitat reports it.

    Returns:
        np.ndarray: (N, 3).
    """
    from delta import frames

    habitat_from_camera = frames.quaternion_matrix(*lens_rotation_wxyz)
    relative = np.asarray(points, dtype=float) - np.asarray(lens_position, dtype=float)
    return (frames.C_FROM_HABITAT_CAMERA @ habitat_from_camera.T @ relative.T).T


def in_view(optical, hfov_degrees, aspect, max_range):
    """Which optical points the camera's picture covers, within range.

    Args:
        optical (np.ndarray): (N, 3) from optical_points().
        hfov_degrees (float): the camera's horizontal field of view.
        aspect (float): picture height / width.
        max_range (float): metres.

    Returns:
        np.ndarray: (N,) bool.
    """
    x, y, z = optical[:, 0], optical[:, 1], optical[:, 2]
    tan_h = math.tan(math.radians(hfov_degrees) / 2.0)
    tan_v = tan_h * aspect
    distance = np.linalg.norm(optical, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((z > MIN_RANGE) & (distance <= max_range)
                & (np.abs(x) <= tan_h * z) & (np.abs(y) <= tan_v * z))


def probe_points(centre, size):
    """Where to aim rays at an object: its centre, and halfway out along each side.

    A sofa half in the picture, or half behind a chair, is still seen: any one
    of these points visible is enough.
    """
    cx, cy, cz = centre
    sx, sz = 0.25 * size[0], 0.25 * size[2]
    return np.array([[cx, cy, cz], [cx + sx, cy, cz], [cx - sx, cy, cz],
                     [cx, cy, cz + sz], [cx, cy, cz - sz]], dtype=float)


# ---------------------------------------------------------------------
# The objects in the house
# ---------------------------------------------------------------------

class Thing:
    """One labelled object: what it is, and its box in the Habitat world."""

    def __init__(self, obj, label):
        self.obj = obj
        self.object_id = int(obj.object_id)
        self.handle = str(obj.handle)
        self.label = label
        self.refresh()

    def refresh(self):
        """Re-reads its box (after it was moved)."""
        self.low, self.high = world_box(self.obj)
        self.centre = 0.5 * (self.low + self.high)
        self.size = self.high - self.low


def world_box(obj):
    """An object's box in the Habitat world: (low corner, high corner).

    Its scene node's box (or, failing that, its collision box) is in the
    object's own axes; the eight corners are put where the object is and the
    box round them taken.
    """
    import magnum as mn

    for read in (lambda: obj.root_scene_node.cumulative_bb, lambda: obj.aabb):
        try:
            box = read()
        except AttributeError:
            continue
        low, high = box.min, box.max
        transformation = obj.transformation
        placed = np.array([list(transformation.transform_point(mn.Vector3(x, y, z)))
                           for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])],
                          dtype=float)
        if np.isfinite(placed).all() and np.ptp(placed, axis=0).max() > 0.0:
            return placed.min(axis=0), placed.max(axis=0)
    raise ValueError("no box")


def object_label(obj, categories):
    """An object's class name, or None if HSSD gave it none."""
    semantic_id = 0
    try:
        semantic_id = int(obj.semantic_id)
    except (AttributeError, TypeError, ValueError):
        pass
    if semantic_id <= 0:
        try:
            semantic_id = int(obj.creation_attributes.semantic_id)
        except (AttributeError, TypeError, ValueError):
            semantic_id = 0
    return categories.get(semantic_id)


class HouseObjects:
    """The labelled furniture of the house, and what the camera can see of it."""

    def __init__(self, simulator, categories, ignore_ids=()):
        self.simulator = simulator
        self.categories = categories
        self.ignore_ids = set(ignore_ids)
        self.reload()

    def reload(self):
        manager = self.simulator.get_rigid_object_manager()
        self.things = []
        for obj in manager.get_objects_by_handle_substring().values():
            if int(obj.object_id) in self.ignore_ids:
                continue
            label = object_label(obj, self.categories)
            if label is None:
                continue
            try:
                self.things.append(Thing(obj, label))
            except Exception:       # an object with no box: nothing to see
                continue
        self.by_id = {thing.object_id: thing for thing in self.things}

    def sightings(self, lens_position, lens_rotation_wxyz, hfov_degrees, aspect, max_range):
        """What a perfect detector would report from this lens pose.

        Returns:
            list[dict]: {"label", "xyz": the centre in optical axes, "size": [x, y, z]}.
        """
        import magnum as mn

        if not self.things:
            return []

        centres = np.array([thing.centre for thing in self.things])
        optical = optical_points(centres, lens_position, lens_rotation_wxyz)
        # Anything whose centre is well outside the picture is skipped before
        # any ray is cast; the probes below allow for its size.
        reach = np.array([0.5 * float(np.linalg.norm(thing.size)) for thing in self.things])
        near = np.linalg.norm(optical, axis=1) <= max_range + reach

        found = []
        origin = mn.Vector3(*[float(v) for v in lens_position])

        for index in np.flatnonzero(near):
            thing = self.things[index]
            probes = probe_points(thing.centre, thing.size)
            probes_optical = optical_points(probes, lens_position, lens_rotation_wxyz)
            visible = in_view(probes_optical, hfov_degrees, aspect, max_range)

            for probe, inside in zip(probes, visible):
                if not inside:
                    continue
                if self._line_of_sight(origin, probe, thing):
                    found.append({
                        "label": thing.label,
                        "xyz": [round(float(v), 3) for v in optical[index]],
                        "size": [round(float(v), 3) for v in thing.size],
                    })
                    break

        return found

    def _line_of_sight(self, origin, target, thing):
        """True if a ray from the lens reaches `thing` before anything else."""
        import habitat_sim
        import magnum as mn

        direction = mn.Vector3(*[float(v) for v in target]) - origin
        distance = float(direction.length())
        if distance < 1e-6:
            return True
        ray = habitat_sim.geo.Ray(origin, direction / distance)
        result = self.simulator.cast_ray(ray, max_distance=distance + 0.5)
        for hit in result.hits if result.has_hits() else []:
            if hit.object_id in self.ignore_ids:
                continue
            return hit.object_id == thing.object_id or hit.ray_distance >= distance - SIGHTING_MARGIN
        return True


# ---------------------------------------------------------------------
# Rearranging
# ---------------------------------------------------------------------

def plan_rearrangement(simulator, pathfinder, random_floor_point, floor_y, keep_clear,
                       categories, seed, moves=2, removals=1, additions=1, floor_island=-1):
    """Picks what to change: `moves` pieces moved, `removals` taken away, `additions` new.

    Args:
        simulator: the habitat_sim.Simulator.
        pathfinder: its navmesh, as it is before anything moves.
        random_floor_point (callable): a random navigable floor point (Habitat).
        floor_y (float): the floor's height.
        keep_clear (list): Habitat points to keep furniture well away from
            (the drone's starting spot).
        categories (dict): semantic_id -> name.
        seed (int): the same seed gives the same changes.
        floor_island (int): the navmesh island that is the house's floor.

    Returns:
        list[dict]: the changes (apply_ops()). Each has "op" ("move", "remove"
        or "add"), "label", the object's handle or template, and where it goes.
    """
    rng = np.random.default_rng(seed)
    house = HouseObjects(simulator, categories)

    candidates = []
    for thing in house.things:
        if thing.label not in MOVABLE:
            continue
        if abs(thing.low[1] - floor_y) > 0.15:            # not standing on this floor
            continue
        if max(thing.size[0], thing.size[2]) > 2.6:       # too big to find room for
            continue
        try:
            snapped = np.array(pathfinder.snap_point(thing.centre.tolist(), floor_island), dtype=float)
        except TypeError:
            snapped = np.array(pathfinder.snap_point(thing.centre.tolist()), dtype=float)
        if not np.isfinite(snapped).all() or math.hypot(*(snapped - thing.centre)[[0, 2]]) > 1.5:
            continue                                       # not in the house
        candidates.append(thing)

    rng.shuffle(candidates)
    wanted = moves + removals + additions
    chosen = candidates[:wanted]
    if len(chosen) < wanted:
        print(f"Rearranging: only {len(chosen)} movable pieces found; changing what there is")

    placed = []                      # (x, z, radius) of where things go
    ops = []
    roles = ["move"] * moves + ["remove"] * removals + ["add"] * additions

    for thing, role in zip(chosen, roles):
        if role == "remove":
            ops.append({"op": "remove", "handle": thing.handle, "label": thing.label,
                        "from": thing.centre.tolist()})
            continue

        spot = _find_spot(simulator, pathfinder, random_floor_point, thing, keep_clear, placed, rng)
        if spot is None:
            print(f"Rearranging: no room found for the {thing.label}; leaving it")
            continue

        shift = np.array([spot[0] - thing.centre[0], spot[1] - thing.low[1], spot[2] - thing.centre[2]])
        translation = (np.array(thing.obj.translation, dtype=float) + shift).tolist()
        rotation = thing.obj.rotation
        rotation_wxyz = [float(rotation.scalar)] + [float(v) for v in rotation.vector]
        radius = 0.5 * math.hypot(thing.size[0], thing.size[2])
        placed.append((spot[0], spot[2], radius))

        if role == "move":
            ops.append({"op": "move", "handle": thing.handle, "label": thing.label,
                        "from": thing.centre.tolist(), "to": (thing.centre + shift).tolist(),
                        "translation": translation})
        else:
            ops.append({"op": "add", "template": str(thing.obj.creation_attributes.handle),
                        "label": thing.label, "to": (thing.centre + shift).tolist(),
                        "translation": translation, "rotation": rotation_wxyz})
    return ops


def _find_spot(simulator, pathfinder, random_floor_point, thing, keep_clear, placed, rng, tries=400):
    """A floor point with room for `thing`, or None."""
    import habitat_sim
    import magnum as mn

    radius = 0.5 * math.hypot(thing.size[0], thing.size[2])
    height = float(thing.size[1])

    for _ in range(tries):
        pathfinder.seed(int(rng.integers(1 << 30)))
        point = np.array(random_floor_point(), dtype=float)
        if not np.isfinite(point).all():
            continue
        if math.hypot(point[0] - thing.centre[0], point[2] - thing.centre[2]) < 2.5:
            continue
        if any(math.hypot(point[0] - p[0], point[2] - p[2]) < 1.5 + radius for p in keep_clear):
            continue
        if any(math.hypot(point[0] - x, point[2] - z) < radius + r + 0.2 for x, z, r in placed):
            continue
        # The navmesh is for a drone of radius r0 and stays that far from
        # anything; the piece needs its own radius clear, plus a margin.
        clearance = float(pathfinder.distance_to_closest_obstacle(point.tolist(), max_search_radius=3.0))
        agent_radius = float(getattr(getattr(pathfinder, "nav_mesh_settings", None), "agent_radius", 0.15))
        if clearance + agent_radius < radius + 0.1:
            continue
        # Nothing overhead (a table top): the drone fits under, furniture doesn't.
        blocked = False
        for dx, dz in ((0, 0), (radius * 0.7, 0), (-radius * 0.7, 0), (0, radius * 0.7), (0, -radius * 0.7)):
            ray = habitat_sim.geo.Ray(mn.Vector3(point[0] + dx, point[1] + 0.05, point[2] + dz),
                                      mn.Vector3(0.0, 1.0, 0.0))
            result = simulator.cast_ray(ray, max_distance=height + 0.15)
            if result.has_hits():
                blocked = True
                break
        if not blocked:
            return point
    return None


def apply_ops(simulator, ops):
    """Makes the changes plan_rearrangement() chose. Returns how many were made."""
    import habitat_sim
    import magnum as mn

    manager = simulator.get_rigid_object_manager()
    static = habitat_sim.physics.MotionType.STATIC
    kinematic = habitat_sim.physics.MotionType.KINEMATIC
    done = 0

    for op in ops:
        try:
            if op["op"] == "remove":
                manager.remove_object_by_handle(op["handle"])
            elif op["op"] == "move":
                obj = manager.get_object_by_handle(op["handle"])
                obj.motion_type = kinematic          # a static object refuses to move
                obj.translation = mn.Vector3(*op["translation"])
                obj.motion_type = static
            elif op["op"] == "add":
                obj = manager.add_object_by_template_handle(op["template"])
                obj.motion_type = kinematic
                w, x, y, z = op["rotation"]
                obj.rotation = mn.Quaternion(mn.Vector3(x, y, z), w)
                obj.translation = mn.Vector3(*op["translation"])
                obj.motion_type = static
            done += 1
        except Exception as error:
            print(f"Rearranging: could not {op['op']} the {op.get('label', 'object')} ({error!r})")
    return done


def describe(ops):
    """The changes, one line each, in the brain's axes (x east, y north)."""
    from delta import frames

    lines = []
    for op in ops:
        if op["op"] == "remove":
            x, y, _ = frames.world_point(op["from"])
            lines.append(f"  removed  {op['label']:<18} was at ({x:6.2f}, {y:6.2f})")
        elif op["op"] == "move":
            a, b = frames.world_point(op["from"]), frames.world_point(op["to"])
            lines.append(f"  moved    {op['label']:<18} ({a[0]:6.2f}, {a[1]:6.2f}) -> ({b[0]:6.2f}, {b[1]:6.2f}),"
                         f" {math.hypot(b[0] - a[0], b[1] - a[1]):.1f} m")
        else:
            x, y, _ = frames.world_point(op["to"])
            lines.append(f"  added    {op['label']:<18} at ({x:6.2f}, {y:6.2f})")
    return "\n".join(lines)
