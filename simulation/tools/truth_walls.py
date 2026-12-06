"""How thick the outside walls really are, measured from the house itself.

Inside walls need no guessing: they are the gap between two room floors,
and the plan has both. An OUTSIDE wall has a room on one side and nothing
on the other, so its thickness was the one number in the house plan that
came from a sensible default rather than from the house.

It is measured here by asking the house, a spot at a time. A ray dropped
straight down from just under the ceiling reports the top of whatever is
below it: the floor of a room, the ground outside, or the top of a wall.
Starting inside a wall and stepping outward in both directions until the
ray stops finding something built gives that wall's thickness -- and
which side is the room never has to be worked out, because the building
stops at a face either way.

A camera was tried first and could not do it: an orthographic depth
sensor ignores its own near plane, so the roof sits in front of the whole
house and nothing below it is ever seen.

    python tools/truth_walls.py --map viewer/data/102816036_truth

Writes the measured thickness into the map, where procedural.py reads it.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import map_forms  # noqa: E402
import procedural  # noqa: E402

STANDING = 0.45           # metres up: higher than this is something built
STEP = 0.02               # how finely the walk outward is taken
FURTHEST = 0.90           # a wall wider than this is not one wall
ALONG = 0.40              # metres between the places each wall is measured
FROM = 2.10               # the height the ray is dropped from
ENOUGH = 20               # fewer measurements than this is not an answer


class Overhead:
    """What is the highest thing under the ceiling at this spot?"""

    def __init__(self, simulator, frames):
        import habitat_sim

        self.simulator = simulator
        self.frames = frames
        self.ray = habitat_sim.geo.Ray
        self.remembered = {}

    def top_at(self, spot):
        key = (round(spot[0], 2), round(spot[1], 2))

        if key in self.remembered:
            return self.remembered[key]

        start = self.frames.habitat_point([spot[0], spot[1], FROM])
        down = self.frames.habitat_point([0.0, 0.0, -1.0])
        found = self.simulator.cast_ray(self.ray(start, down), max_distance=FROM + 0.5)

        best = -9.0

        for hit in found.hits:
            height = float(self.frames.world_point(np.asarray(hit.point))[2])

            if height > best:
                best = height

        self.remembered[key] = best

        return best

    def standing_at(self, spot):
        return self.top_at(spot) > STANDING


def main(args):
    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())
    rooms = map_forms.indoor(fields)

    from delta import frames as fr                              # noqa: E402
    from delta.sim import World                                 # noqa: E402

    world = World(stage="process")
    look = Overhead(world.simulator, fr)

    openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in fields.get("doors", [])]
    outside = [w for w in procedural.wall_runs(rooms, openings)
               if w["base"] == 0.0 and w["size"][1] > 0.20 and w["size"][0] >= 1.0]

    print(f"{len(outside)} stretches of outside wall to measure")

    def reaches(seat, way):
        """How far the building goes from here, that way."""
        gone = 0.0

        while gone < FURTHEST:
            if not look.standing_at(seat + way * (gone + STEP)):
                return gone

            gone += STEP

        return None                            # still building: not one wall

    found = []
    missed = 0

    for wall in outside:
        here = np.array(wall["centre"], float)
        angle = wall["angle"]
        along = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-math.sin(angle), math.cos(angle)])

        run = wall["size"][0]

        for slide in np.arange(-run / 2 + 0.4, run / 2 - 0.4 + 1e-9, ALONG):
            seat = here + along * slide

            if not look.standing_at(seat):
                missed += 1
                continue

            one = reaches(seat, across)
            other = reaches(seat, -across)

            if one is None or other is None:
                missed += 1
                continue

            thick = one + other + STEP

            if 0.05 < thick < FURTHEST:
                found.append(thick)

    print(f"  {len(found)} places answered, {missed} did not "
          f"({len(look.remembered):,} rays)")

    if len(found) < ENOUGH:
        raise SystemExit("Not enough of the wall could be measured to trust it.")

    found = np.array(found)
    measured = round(float(np.median(found)), 3)

    print(f"  thickness: median {measured * 100:.1f} cm, "
          f"25th {np.percentile(found, 25) * 100:.1f}, "
          f"75th {np.percentile(found, 75) * 100:.1f} cm")
    print(f"  the plan had been assuming {procedural.OUTSIDE * 100:.0f} cm")

    fields["outside_wall"] = measured
    (where / "map.json").write_text(json.dumps(fields))
    print(f"  written into {where / 'map.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="viewer/data/102816036_truth")

    main(parser.parse_args())
