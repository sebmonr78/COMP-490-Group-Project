"""Find the doorways, by walking the walls and asking where you get through.

A room outline says where a wall stands; it does not say where the gap in
it is. Rather than guess, this asks the house: along every stretch of wall,
sample the line every few centimetres and ask the navmesh whether that spot
can be stood in. A wall is not standable; a doorway is. A long enough run
of standable spots IS the doorway, and its middle and width come out with
it -- no detector, no threshold on appearance.

The navmesh used is the drone's own, so a "doorway" here means a gap the
drone can actually pass, which is the useful meaning for navigation.

Writes the openings back into the map's own file, where tools/procedural.py
reads them and cuts them out of the walls.

    python tools/truth_doors.py --map viewer/data/102816036_truth
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import procedural  # noqa: E402

STEP = 0.05               # metres between samples along a wall
NARROWEST = 0.55          # a gap narrower than this is not a doorway
WIDEST = 3.00             # wider than this is an open side, not a door
SLACK = 0.12              # how far a sample may be snapped and still count


def standable(pathfinder, x, y, floor):
    """Can you stand at this spot on the floor? The navmesh decides."""
    import habitat_sim  # noqa: F401  (imported for its side effects)

    point = np.array([x, floor, -y], np.float32)
    snapped = pathfinder.snap_point(point)

    if not np.isfinite(snapped).all():
        return False

    moved = np.array(snapped, np.float32) - point

    return abs(moved[0]) < SLACK and abs(moved[2]) < SLACK and abs(moved[1]) < 0.6


def openings_in(wall, pathfinder, floor):
    """The standable runs along one stretch of wall."""
    start, end = wall["span"]
    steps = max(int((end - start) / STEP), 2)
    found, run = [], None

    for i in range(steps + 1):
        along = start + (end - start) * i / steps
        place = along * wall["along"] + wall["offset"] * wall["across"]
        open_here = standable(pathfinder, place[0], place[1], floor)

        if open_here and run is None:
            run = along
        elif not open_here and run is not None:
            found.append((run, along))
            run = None

    if run is not None:
        found.append((run, end))

    doors = []

    for low, high in found:
        width = high - low

        if not (NARROWEST <= width <= WIDEST):
            continue

        middle = (low + high) / 2
        place = middle * wall["along"] + wall["offset"] * wall["across"]

        doors.append({
            "xy": [round(float(place[0]), 3), round(float(place[1]), 3)],
            "width": round(float(width), 2),
            "found_by": "navmesh",
        })

    return doors


def main(args):
    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())
    rooms = [r for r in fields["rooms"] if not r.get("outdoors")]

    print(f"{fields['name']}: {len(rooms)} rooms")

    from delta.sim import World  # noqa: E402  (slow import, only needed here)

    world = World(stage="process")
    pathfinder = world.pathfinder

    if not pathfinder.is_loaded:
        raise SystemExit("No navmesh: cannot tell a doorway from a wall.")

    floor = float(args.floor)
    walls = procedural.merge_edges(rooms)
    doors = []

    for wall in walls:
        doors.extend(openings_in(wall, pathfinder, floor))

    # Two rooms share one doorway, so the same gap is found twice.
    kept = []

    for door in sorted(doors, key=lambda d: -d["width"]):
        here = np.array(door["xy"])

        if any(np.linalg.norm(here - np.array(other["xy"])) < 0.5 for other in kept):
            continue

        kept.append(door)

    fields["doors"] = kept
    (where / "map.json").write_text(json.dumps(fields, indent=1))

    widths = np.array([d["width"] for d in kept]) if kept else np.array([0.0])

    print(f"  walls      {len(walls)} stretches searched")
    print(f"  doorways   {len(kept)} found, "
          f"{widths.min():.2f}-{widths.max():.2f} m (median {np.median(widths):.2f} m)")
    print(f"  written    {where / 'map.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="an export folder")
    parser.add_argument("--floor", default=0.1, type=float, help="height of the floor")

    main(parser.parse_args())
