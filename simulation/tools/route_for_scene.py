"""The 24-stop route, written out again for whatever house you point it at.

tests/scripts/old_route.json is 24 stops of hand-typed Habitat coordinates
in house 102816036. That is the route every mapping number so far was
measured on, which makes it the route a SECOND house has to be driven on
too -- otherwise "the drone did worse there" could just mean "it was given
a different job there".

So the stops are placed again, by a rule instead of by hand:

    1  take the indoor rooms from the scene's own semantic file
    2  put a stop at each room's centre, snapped onto the drone's own
       indoor navmesh island -- if nothing in a room can be reached, that
       room gets no stop and is named in the report
    3  a room over `SPLIT` m2 gets a second stop, so a big open room is
       not covered from one spot
    4  order the stops by driving distance, nearest first from the start,
       and come back to the first stop at the end -- the same shape as the
       old route, which ends where it began

Everything AT a stop is copied from old_route.json move for move: look
round on the floor with the cameras down, climb to 1.35 m with them up,
look round again, land. Nothing about the drone's behaviour changes, only
where it is sent.

The route is truth-derived, which is allowed and is the point: a route is
the examiner's instruction to the drone, like `old_route.json` before it,
not something the drone's own map is built from. The brain never sees this
file; the window drives it.

    HSSD_SCENE=102816852 ~/miniconda3/envs/habitat/bin/python \\
        tools/route_for_scene.py --out tests/scripts/route_102816852.json

Needs the simulator, for the navmesh and the indoor island.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SPLIT = 20.0              # m2: a room bigger than this gets a second stop
INSET = 0.35              # m: how far inside a room's edge a stop may be placed
SNAP = 1.20               # m: how far a room centre may be snapped and still count

# Rooms the drone could never map from inside the house. truth_layout.py has
# the same list; HSSD also uses the bare label "outdoor", which that copy
# misses, so it is included here.
OUTDOORS = {"porch/terrace/deck/driveway", "yard", "garage", "outdoor", "balcony"}


def rooms_of(scene, root):
    """The indoor rooms of this scene, from its own semantic file."""
    path = root / "semantics" / "scenes" / f"{scene}.semantic_config.json"
    regions = json.loads(path.read_text())["region_annotations"]

    out = []

    for region in regions:
        if region["label"] in OUTDOORS:
            continue

        loop = [(p[0], p[2]) for p in region["poly_loop"]]
        area = 0.0

        for i in range(len(loop)):
            x1, z1 = loop[i]
            x2, z2 = loop[(i + 1) % len(loop)]
            area += x1 * z2 - x2 * z1

        out.append({
            "name": region["name"],
            "label": region["label"],
            "loop": loop,
            "area": abs(area) / 2.0,
            "floor": region["floor_height"],
        })

    return out


def inside(loop, x, z):
    """Is (x, z) inside this room outline? Ray crossing, as usual."""
    hit = False
    n = len(loop)

    for i in range(n):
        x1, z1 = loop[i]
        x2, z2 = loop[(i + 1) % n]

        if (z1 > z) != (z2 > z):
            cross = x1 + (z - z1) * (x2 - x1) / (z2 - z1)

            if x < cross:
                hit = not hit

    return hit


def candidates(room, parts):
    """Where in this room to try for a stop: the centre, or two halves of it."""
    xs = [p[0] for p in room["loop"]]
    zs = [p[1] for p in room["loop"]]

    if parts == 1:
        return [((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2)]

    # Split along the room's longer side.
    if max(xs) - min(xs) >= max(zs) - min(zs):
        mid = (min(zs) + max(zs)) / 2

        return [(min(xs) + (max(xs) - min(xs)) * f, mid) for f in (0.28, 0.72)]

    mid = (min(xs) + max(xs)) / 2

    return [(mid, min(zs) + (max(zs) - min(zs)) * f) for f in (0.28, 0.72)]


def reachable(world, room, want, floor_y):
    """Points in this room the drone can actually get to, as close to `want`
    as the navmesh allows. Tries the asked-for spot, then a ring around it."""
    import habitat_sim  # noqa: F401

    pathfinder = world.pathfinder
    island = world.floor_island
    found = []

    for x, z in want:
        best = None

        tries = [(x, z)]

        # If the centre of a room is inside the sofa, try a ring around it.
        for radius in (0.5, 0.9, 1.4):
            for k in range(12):
                angle = 2 * math.pi * k / 12
                tries.append((x + radius * math.cos(angle),
                              z + radius * math.sin(angle)))

        for tx, tz in tries:
            point = np.array([tx, floor_y, tz], np.float32)
            snapped = pathfinder.snap_point(point, island_index=island)

            if not np.isfinite(np.array(snapped)).all():
                continue

            snapped = np.array(snapped, float)
            moved = math.hypot(snapped[0] - tx, snapped[2] - tz)

            if moved > SNAP:
                continue

            if not inside(room["loop"], snapped[0], snapped[2]):
                continue

            best = (float(snapped[0]), float(snapped[2]))
            break

        if best is not None:
            found.append(best)

    return found


def order(world, stops, start, floor_y):
    """Nearest first by driving distance, not by straight line: in a flat with
    a hallway spine those are very different orders."""
    import habitat_sim

    pathfinder = world.pathfinder

    def drive(a, b):
        path = habitat_sim.ShortestPath()
        path.requested_start = np.array([a[0], floor_y, a[1]], np.float32)
        path.requested_end = np.array([b[0], floor_y, b[1]], np.float32)

        if pathfinder.find_path(path) and math.isfinite(path.geodesic_distance):
            return float(path.geodesic_distance)

        return float("inf")

    left = list(stops)
    here = start
    route = []

    while left:
        nearest = min(left, key=lambda s: drive(here, s))
        route.append(nearest)
        left.remove(nearest)
        here = nearest

    return route


def at_a_stop(number, where):
    """One stop, move for move as old_route.json does it."""
    return [
        {"label": f"stop {number}: drive"},
        {"goto": [round(where[0], 3), round(where[1], 3)]},
        {"label": f"stop {number}: look round"},
        {"turn": 360, "speed": 60},
        {"label": f"stop {number}: fly up, look round"},
        {"tilt": 30},
        {"fly": 1.35},
        {"turn": 360, "speed": 60},
        {"label": f"stop {number}: land"},
        {"land": True},
        {"tilt": -15},
    ]


def main(args):
    from delta.sim import World, load_project_config, resolve_dataset_paths

    config = load_project_config()
    scene = config["dataset"]["scene_id"]
    root, _, _, _ = resolve_dataset_paths(config)

    print(f"scene {scene}")

    world = World()
    floor_y = float(world.drone.floor_position.y)
    start = (float(world.drone.floor_position.x), float(world.drone.floor_position.z))

    print(f"  start        x {start[0]:.2f}  z {start[1]:.2f}  floor y {floor_y:.2f}")
    print(f"  indoor floor {world.pathfinder.island_area(world.floor_island):.1f} m2"
          f"  (island {world.floor_island} of {world.pathfinder.num_islands})")

    rooms = rooms_of(scene, root)
    print(f"  rooms        {len(rooms)} indoors by the scene's own file")

    stops, skipped = [], []

    for room in sorted(rooms, key=lambda r: -r["area"]):
        parts = 2 if room["area"] > SPLIT else 1
        got = reachable(world, room, candidates(room, parts), floor_y)

        if not got:
            skipped.append(room)
            continue

        for point in got:
            stops.append(point)

        print(f"    {room['label']:<22} {room['area']:6.1f} m2  "
              f"{len(got)} stop{'s' if len(got) != 1 else ''}")

    for room in skipped:
        print(f"    {room['label']:<22} {room['area']:6.1f} m2  "
              f"NO STOP -- the drone cannot reach inside it")

    route = order(world, stops, start, floor_y)

    print(f"  stops        {len(route)} placed, {len(skipped)} rooms unreachable")

    script = [
        {"wait_for": "ready", "timeout": 300},
        {"wait": 3},
        {"tilt": -15},
    ]

    for i, where in enumerate(route, 1):
        script += at_a_stop(i, where)

    # The old route's last stop is its first one again: back where it began,
    # which is the loop closure the whole drive is scored on.
    script += at_a_stop(len(route) + 1, route[0])

    script += [
        {"wait": 3},
        {"score": "route_map"},
        {"label": "make sure: the unsure places"},
        {"explore": 300},
        {"wait": 4},
        {"score": "route_explore_map"},
        {"build_replica": True},
        {"wait": 8},
        {"score_replica": "route_replica"},
        {"screenshot": "route_map"},
        {"quit": True},
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(script, indent=2) + "\n")

    print(f"  written      {out}  ({len(route) + 1} stops, {len(script)} steps)")

    world.simulator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="where to write the script")
    main(parser.parse_args())
