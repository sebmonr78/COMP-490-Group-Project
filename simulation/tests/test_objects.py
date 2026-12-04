"""Check the oracle object detector and the furniture rearranging (house_objects.py).

Run it:

    conda activate habitat
    cd ~/COMP-490-Group-Project/simulation
    python tests/test_objects.py

No window opens. The first checks are plain arithmetic and run anywhere
(`python tests/test_objects.py --no-house` runs only those). The rest load
the house -- three times, so it takes a minute or two.

What matters most here is that the sim and the brain agree on where things
are. The sim reports a sighting in the camera's own axes; the brain turns it
back into a map position with its own frame arithmetic (delta/frames.py).
If those two disagreed by a sign, every object would land on the wrong side
of the drone and nothing would ever look like it moved -- or everything
would. `a_sighting_lands_where_the_object_is` checks they agree.
"""

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from delta import frames
from delta import house_objects


def _quaternion_about_y(angle):
    """Habitat's rotation for a camera turned `angle` radians left (about +Y), wxyz."""
    return [math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0]


# ---------------------------------------------------------------------
# Arithmetic: no house needed
# ---------------------------------------------------------------------

def the_camera_looks_down_minus_z():
    """Habitat's unturned camera looks north (-Z): a point there is straight ahead."""
    optical = house_objects.optical_points([[0.0, 1.0, -3.0]], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0])[0]
    assert np.allclose(optical, [0.0, 0.0, 3.0]), f"straight ahead came out at {optical}"

    right = house_objects.optical_points([[1.0, 1.0, -3.0]], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0])[0]
    assert right[0] > 0, "a point to the east should be to the right (+x)"

    up = house_objects.optical_points([[0.0, 2.0, -3.0]], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0])[0]
    assert up[1] < 0, "a point above should be up (-y in optical axes)"

    return "ahead +z, right +x, up -y"


def the_field_of_view_is_the_pictures():
    """In view: inside the picture's edges and range; not behind, not too near."""
    points = np.array([
        [0.0, 0.0, 2.0],       # ahead
        [1.9, 0.0, 2.0],       # just inside a 90 degree view
        [2.1, 0.0, 2.0],       # just outside
        [0.0, 0.0, -2.0],      # behind
        [0.0, 0.0, 0.2],       # too near
        [0.0, 0.0, 6.0],       # too far
        [0.0, 1.6, 2.0],       # below the picture (aspect 0.75: 1.5 at 2 m)
    ])
    seen = house_objects.in_view(points, 90.0, 0.75, 5.0).tolist()
    assert seen == [True, True, False, False, False, False, False], f"got {seen}"

    return "edges, behind, near and far all right"


def a_sighting_lands_where_the_object_is():
    """The sim's camera axes and the brain's frame arithmetic agree (frames.py)."""
    rng = np.random.default_rng(3)
    worst = 0.0

    for _ in range(200):
        lens = rng.uniform(-5, 5, 3)
        rotation = _quaternion_about_y(rng.uniform(-math.pi, math.pi))
        target = lens + rng.uniform(-3, 3, 3)

        optical = house_objects.optical_points([target], lens, rotation)[0]

        # What the brain does with it (objects.py): optical -> its world
        world_from_base = frames.world_from_habitat_camera(lens, rotation)
        world_from_optical = frames.world_from_optical(world_from_base)
        in_world = world_from_optical[:3, :3] @ optical + world_from_optical[:3, 3]

        worst = max(worst, float(np.linalg.norm(in_world - frames.world_point(target))))

    assert worst < 1e-9, f"a sighting landed {worst:.3f} m from its object"

    return f"200 random poses, worst {worst:.1e} m"


def the_categories_have_names():
    assert house_objects.CATEGORIES[6] == "chair" and house_objects.CATEGORIES[28] == "washer dryer"
    assert house_objects.MOVABLE <= set(house_objects.CATEGORIES.values()), "a movable class HSSD doesn't have"
    found = house_objects.load_categories(None)
    assert len(found) == 28

    return "28 classes, the movable ones among them"


ARITHMETIC = [
    the_camera_looks_down_minus_z,
    the_field_of_view_is_the_pictures,
    a_sighting_lands_where_the_object_is,
    the_categories_have_names,
]


# ---------------------------------------------------------------------
# In the house
# ---------------------------------------------------------------------

def _look_around(world, house, steps=12):
    """Turn on the spot; every sighting, with the lens pose it was seen from."""
    camera = world.rig.camera(world.rig.stereo_pair[0])
    width, height = world.rig.resolution("process")
    seen = []
    for step in range(steps):
        world.face(step * 2.0 * math.pi / steps)
        lens = world.start_rig(draw=False)
        for sighting in house.sightings(lens["true_position"], lens["true_rotation"],
                                        float(camera.hfov), height / float(width), 5.0):
            seen.append((sighting, lens))
    return seen


def the_house_has_labelled_furniture(world, house):
    labels = sorted({thing.label for thing in house.things})
    assert len(house.things) >= 10, f"only {len(house.things)} labelled objects: are HSSD's semantics there?"
    return f"{len(house.things)} pieces, {len(labels)} kinds: {', '.join(labels[:6])}..."


def looking_around_sees_furniture_where_it_is(world, house):
    """Every sighting, turned back into the house, is at a real object of that class."""
    seen = _look_around(world, house)
    assert seen, "turned a full circle at the start and saw nothing"

    worst = 0.0
    for sighting, lens in seen:
        rotation = frames.quaternion_matrix(*lens["true_rotation"])
        point = np.asarray(lens["true_position"]) + rotation @ (
            frames.C_FROM_HABITAT_CAMERA @ np.asarray(sighting["xyz"]))
        nearest = min(float(np.linalg.norm(thing.centre - point))
                      for thing in house.things if thing.label == sighting["label"])
        worst = max(worst, nearest)
    assert worst < 0.01, f"a sighting was {worst:.2f} m from any {sighting['label']}"

    return f"{len(seen)} sightings in a full turn, all on their objects"


def nothing_is_seen_through_a_wall(world, house):
    """No sighting of an object whose every probe ray is blocked first."""
    import habitat_sim
    import magnum as mn

    seen = _look_around(world, house)
    for sighting, lens in seen:
        origin = mn.Vector3(*lens["true_position"])
        rotation = frames.quaternion_matrix(*lens["true_rotation"])
        point = np.asarray(lens["true_position"]) + rotation @ (
            frames.C_FROM_HABITAT_CAMERA @ np.asarray(sighting["xyz"]))
        thing = min((t for t in house.things if t.label == sighting["label"]),
                    key=lambda t: float(np.linalg.norm(t.centre - point)))
        clear = any(house._line_of_sight(origin, probe, thing)
                    for probe in house_objects.probe_points(thing.centre, thing.size))
        assert clear, f"the {thing.label} was reported with nothing but walls in between"

    return "every sighting had a clear line"


def rearranging_is_repeatable_and_real(world, house):
    """Same seed, same changes; the changes are really made; the start is the same."""
    from delta.sim import World

    plain_start = np.array(world.drone.floor_position, dtype=float)
    world.close()

    first = World(rearrange=5)
    ops = list(first.rearranged)
    start = np.array(first.drone.floor_position, dtype=float)
    manager = first.simulator.get_rigid_object_manager()

    assert ops, "nothing was rearranged: no movable furniture found?"
    assert np.linalg.norm(start[[0, 2]] - plain_start[[0, 2]]) < 0.05, \
        f"a rearranged run starts {np.linalg.norm(start - plain_start):.2f} m from the usual spot"

    for op in ops:
        if op["op"] == "remove":
            assert not manager.get_objects_by_handle_substring(op["handle"]), f"the {op['label']} is still there"
        elif op["op"] == "move":
            obj = manager.get_object_by_handle(op["handle"])
            assert np.allclose(np.array(obj.translation), op["translation"], atol=1e-3), \
                f"the {op['label']} did not move"
            moved = math.dist(op["from"][::2], op["to"][::2])
            assert moved >= 2.5, f"the {op['label']} moved only {moved:.1f} m"

    # The drone drives round the furniture where it is now
    for op in ops:
        if op["op"] in ("move", "add"):
            snapped = np.array(first.pathfinder.snap_point(op["to"]), dtype=float)
            assert not np.isfinite(snapped).all() or math.dist(snapped[::2], op["to"][::2]) > 0.15, \
                f"the navmesh still runs through the new spot of the {op['label']}"
    first.close()

    second = World(rearrange=5)
    again = list(second.rearranged)
    second.close()
    assert [(o["op"], o["label"], [round(v, 3) for v in o.get("to", o.get("from"))]) for o in ops] == \
           [(o["op"], o["label"], [round(v, 3) for v in o.get("to", o.get("from"))]) for o in again], \
        "the same seed rearranged the house differently"

    return f"{len(ops)} changes, the same twice:\n" + house_objects.describe(ops)


IN_THE_HOUSE = [
    the_house_has_labelled_furniture,
    looking_around_sees_furniture_where_it_is,
    nothing_is_seen_through_a_wall,
    rearranging_is_repeatable_and_real,        # last: it closes the shared world
]


def main():
    failures = 0
    print()

    for test in ARITHMETIC:
        try:
            print(f"PASS  {test.__name__.replace('_', ' '):<48} {test()}")
        except AssertionError as error:
            failures += 1
            print(f"FAIL  {test.__name__.replace('_', ' '):<48} {error}")

    if "--no-house" not in sys.argv:
        from delta.sim import World

        print("\nLoading the house...")
        world = World()
        house = house_objects.HouseObjects(world.simulator, world.categories,
                                           ignore_ids={int(world.drone.object.object_id)})
        print()
        for test in IN_THE_HOUSE:
            try:
                print(f"PASS  {test.__name__.replace('_', ' '):<48} {test(world, house)}")
            except AssertionError as error:
                failures += 1
                print(f"FAIL  {test.__name__.replace('_', ' '):<48} {error}")

    print()
    print("All checks passed" if not failures else f"{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
