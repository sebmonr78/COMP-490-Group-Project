"""A flight that is planned to be SCANNED, not just to be mapped.

route_for_scene.py sends the drone to the middle of each room (twice for a
big one) and has it look round twice. That is enough for a floor map. It is
not enough for a splat: a splat is trained on pictures, and a surface no
picture ever saw is a hole. The tools in those drone videos get good scans
for one reason -- whoever flew the drone made sure every surface was seen
from several sides.

So this flight does the same, with the drone's own moves and nothing
borrowed from the house's meshes:

    1  a stop every SPACING metres inside each indoor room (not just one
       in the middle), snapped onto the drone's own navmesh island
    2  at each stop, three turns on the spot at three heights, with the
       cameras tilted a different way at each:
           on the floor, tilted down   -> floor, rug edges, furniture tops
           0.9 m, level                -> sofas, tables, lower walls
           1.45 m, tilted up           -> upper walls, shelves, the ceiling edge
       turning slowly, so neighbouring pictures overlap by most of a frame
    3  the same "make sure the unsure places" pass at the end that the
       mapping route has

Stops come from the scene's room outlines, which is the examiner telling
the drone where to go, as route_for_scene.py already does. The brain never
sees this file.

    HSSD_SCENE=102816852 ~/miniconda3/envs/habitat/bin/python \\
        tools/scan_route.py --out tests/scripts/scan_102816852.json

Needs the simulator, for the navmesh and the indoor island.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from route_for_scene import (PROJECT_ROOT, candidates, inside, order,  # noqa: E402
                             reachable, rooms_of)

sys.path.insert(0, str(PROJECT_ROOT))

SPACING = 2.5             # m between stops inside a room
EDGE = 0.6                # m: keep a stop this far from the room's own outline
TURN_SPEED = 45           # degrees a second: about 15 degrees between pictures
NEAR = 0.7                # stops closer than NEAR * spacing are one stop


def edge_distance(loop, x, z):
    """How far (x, z) is from the nearest wall of the outline."""
    best = float("inf")

    for i in range(len(loop)):
        x1, z1 = loop[i]
        x2, z2 = loop[(i + 1) % len(loop)]
        dx, dz = x2 - x1, z2 - z1
        length = dx * dx + dz * dz

        if length == 0:
            continue

        t = max(0.0, min(1.0, ((x - x1) * dx + (z - z1) * dz) / length))
        best = min(best, math.hypot(x - (x1 + t * dx), z - (z1 + t * dz)))

    return best


def grid_in(room, spacing):
    """A grid over the room, kept where it is inside and clear of the walls."""
    xs = [p[0] for p in room["loop"]]
    zs = [p[1] for p in room["loop"]]
    out = []

    x = min(xs) + spacing / 2
    while x < max(xs):
        z = min(zs) + spacing / 2
        while z < max(zs):
            if inside(room["loop"], x, z) and edge_distance(room["loop"], x, z) >= EDGE:
                out.append((x, z))
            z += spacing
        x += spacing

    # A narrow room can fall between the grid lines: it still gets its middle.
    return out or candidates(room, 1)


def at_a_scan_stop(number, where):
    """Three turns on the spot, each at its own height and tilt."""
    return [
        {"label": f"scan {number}: drive"},
        {"goto": [round(where[0], 3), round(where[1], 3)]},
        {"label": f"scan {number}: on the floor, looking down"},
        {"tilt": -15},
        {"turn": 360, "speed": TURN_SPEED},
        {"label": f"scan {number}: up to 0.9 m, level"},
        {"tilt": 5},
        {"fly": 0.9},
        {"turn": 360, "speed": TURN_SPEED},
        {"label": f"scan {number}: up to 1.45 m, looking up"},
        {"tilt": 30},
        {"fly": 1.45},
        {"turn": 360, "speed": TURN_SPEED},
        {"label": f"scan {number}: land"},
        {"land": True},
        {"tilt": -15},
    ]


def thin(stops, spacing):
    """Doorways put a stop from each room side by side: keep one."""
    kept = []

    for stop in stops:
        if all(math.hypot(stop[0] - k[0], stop[1] - k[1]) >= spacing * NEAR for k in kept):
            kept.append(stop)

    return kept


def main(args):
    from delta.sim import World, load_project_config, resolve_dataset_paths

    config = load_project_config()
    scene = config["dataset"]["scene_id"]
    root, _, _, _ = resolve_dataset_paths(config)

    print(f"scene {scene}")

    world = World()
    floor_y = float(world.drone.floor_position.y)
    start = (float(world.drone.floor_position.x), float(world.drone.floor_position.z))

    if args.room:
        # One room only (the House lab's "remap this room"): its outline as
        # the drone's own map has it, put into Habitat's (x, z) by the
        # examiner (tools/lab_jobs.py), who knows where the dock stands.
        # Several outlines too (DELTA Home: rooms picked together, a drawn
        # region, the space round an object): {"name", "loops": [...]}.
        given = json.loads(Path(args.room).read_text())
        loops = given.get("loops") or [given["loop"]]
        rooms = []

        for k, points in enumerate(loops):
            loop = [tuple(p) for p in points]
            area = abs(sum(x1 * z2 - x2 * z1 for (x1, z1), (x2, z2) in zip(loop, loop[1:] + loop[:1]))) / 2
            label = given.get("name", "room") + (f" {k + 1}" if len(loops) > 1 else "")
            rooms.append({"name": label, "label": label, "loop": loop, "area": area, "floor": floor_y})
    else:
        rooms = rooms_of(scene, root)
    print(f"  rooms        {len(rooms)} indoors by the scene's own file" if not args.room
          else f"  area         {given.get('name', 'room')}: {len(rooms)} outline(s), "
               f"{sum(r['area'] for r in rooms):.1f} m2, from the drone's own map")

    stops, skipped = [], []

    for room in sorted(rooms, key=lambda r: -r["area"]):
        got = reachable(world, room, grid_in(room, args.spacing), floor_y)

        if not got:
            skipped.append(room)
            continue

        got = thin(got, args.spacing)
        stops += got
        print(f"    {room['label']:<22} {room['area']:6.1f} m2  {len(got)} stops")

    for room in skipped:
        print(f"    {room['label']:<22} {room['area']:6.1f} m2  "
              f"NO STOP -- the drone cannot reach inside it")

    stops = thin(stops, args.spacing)
    route = order(world, stops, start, floor_y)

    pictures = len(route) * 3 * (360 / TURN_SPEED) * 3
    seconds = len(route) * 40 + 300

    print(f"  stops        {len(route)} placed, {len(skipped)} rooms unreachable")
    print(f"  expect       about {pictures:,.0f} pictures, "
          f"{seconds / 60:.0f} minutes of flying")

    script = [
        {"wait_for": "ready", "timeout": 300},
        {"wait": 3},
        {"tilt": -15},
    ]

    for i, where in enumerate(route, 1):
        script += at_a_scan_stop(i, where)

    if args.room:
        # One room: its stops, then home to the dock -- no wandering the
        # rest of the house, which this flight does not remap.
        script += [{"label": "home to the dock"}, {"goto": [round(start[0], 3), round(start[1], 3)]},
                   {"wait": 3}, {"quit": True}]
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(script, indent=2) + "\n")
        print(f"  written      {out}  ({len(route)} stops in the room, {len(script)} steps)")
        world.simulator.close()
        return

    script += at_a_scan_stop(len(route) + 1, route[0])

    script += [
        {"wait": 3},
        {"score": "route_map"},
        {"label": "make sure: the unsure places"},
        {"explore": 300},
        {"wait": 4},
        {"score": "route_explore_map"},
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
    parser.add_argument("--spacing", type=float, default=SPACING,
                        help="metres between stops inside a room")
    parser.add_argument("--room", help="one room only: a JSON file {name, loop: [[x, z], ...]} in Habitat's metres")
    main(parser.parse_args())
