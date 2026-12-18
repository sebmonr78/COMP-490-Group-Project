"""Furniture moved, turned, taken out or put in from the House lab's editor,
live, while the simulator window is open.

    DELTA_LAB_LIVE=web/data/lab/live.json bash run_drone.sh --no-brain

The lab's editor (web/js/lab.js) writes what it holds to that file on every
change -- even while a piece is being dragged -- as the list house_lab.save
takes: every kept piece by its index in the scene file ({"i", "x", "y",
"turn"}), every new one by template ({"template", "x", "y", "turn"}), plan
metres (x = Habitat x, y = -Habitat z), turns in degrees about up. The
window's house follows it, and so does the camera process's copy (mirror()),
so the cameras, the lidar and the drone's bumps all meet the furniture where
it now stands. Nothing is saved from here: the editor's "Save as new version"
writes the scene file.

The examiner's only, like movers.py: the brain is never told; it sees the
room changed, or does not.
"""

import json
from pathlib import Path

import numpy as np

import magnum as mn

import habitat_sim


class Furniture:
    """One house's furniture, as loaded from its scene file, made movable."""

    def __init__(self, simulator, scene_file, floor_y):
        self.simulator = simulator
        self.floor_y = float(floor_y)
        self.rom = simulator.get_rigid_object_manager()
        self.templates = simulator.get_object_template_manager()
        loaded = [self.rom.get_object_by_handle(h) for h in self.rom.get_object_handles()]
        self.pieces = {}           # the scene file's index -> (object, place, turn) as loaded
        taken = set()

        # Which loaded object is which instance in the scene file (the
        # editor's "i"): its template, nearest place.
        for i, inst in enumerate(json.loads(Path(scene_file).read_text())["object_instances"]):
            where = np.array(inst["translation"], float)
            same = [o for o in loaded if o.handle.startswith(inst["template_name"]) and o.handle not in taken]

            if same:
                o = min(same, key=lambda o: np.linalg.norm(np.array(o.translation) - where))
                taken.add(o.handle)
                q = o.rotation
                self.pieces[i] = (o, mn.Vector3(o.translation), mn.Quaternion(q.vector, q.scalar))

        self.added = []            # (template, object) put in from the editor

    def apply(self, objects):
        """The editor's list: kept pieces where they now stand, the rest out
        of sight (100 m under the house), the new ones put in on the floor."""
        up = mn.Vector3.y_axis()
        kept = {item["i"]: item for item in objects if "i" in item}

        moving, still = habitat_sim.physics.MotionType.KINEMATIC, habitat_sim.physics.MotionType.STATIC

        for i, (o, place, turn) in self.pieces.items():
            item = kept.get(i)
            # A static thing cannot be moved: kinematic for the move, then
            # static again, because the navmesh (the ground the drone may
            # roll on, rebuilt by floor_map) is made of static things only.
            # A piece taken out stays kinematic, out of sight and out of it.
            o.motion_type = moving
            if item is None:
                o.translation = place - mn.Vector3(0.0, 100.0, 0.0)
                continue
            o.translation = mn.Vector3(float(item["x"]), place.y, -float(item["y"]))
            o.rotation = mn.Quaternion.rotation(mn.Deg(float(item.get("turn", 0))), up) * turn
            o.motion_type = still

        wanted = [item for item in objects if "i" not in item]

        if [t for t, _ in self.added] != [item["template"] for item in wanted]:
            for _, o in self.added:
                self.rom.remove_object_by_id(o.object_id)
            self.added = []

            for item in wanted:
                handles = self.templates.get_template_handles(item["template"])
                if handles:
                    o = self.rom.add_object_by_template_handle(handles[0])
                    o.motion_type = habitat_sim.physics.MotionType.KINEMATIC
                    self.added.append((item["template"], o))

        for (_, o), item in zip(self.added, wanted):
            o.motion_type = moving
            o.translation = mn.Vector3(float(item["x"]), self.floor_y, -float(item["y"]))
            o.rotation = mn.Quaternion.rotation(mn.Deg(float(item.get("turn", 0))), up)
            o.motion_type = still

    def floor_map(self, settings):
        """Habitat's navmesh made again with the furniture where it now
        stands, so the drone can roll where a piece was and not where it is.
        In memory only: the house's saved navmesh file is left as it was."""
        return self.simulator.recompute_navmesh(self.simulator.pathfinder, settings)

def floor_of(scene_id, fallback):
    """The floor the lab puts new pieces on (house_lab.plan's), so the window
    and a saved version agree."""
    plan = Path(__file__).resolve().parents[1] / "web" / "data" / "lab" / scene_id / "plan.json"

    try:
        return float(json.loads(plan.read_text())["floor"])
    except (OSError, ValueError, KeyError):
        return float(fallback)


def mirror(simulator, scene_file, floor_y, objects, holder):
    """The camera process's copy: `holder` is a dict kept between calls."""
    if "furniture" not in holder:
        holder["furniture"] = Furniture(simulator, scene_file, floor_y)
    holder["furniture"].apply(objects)
