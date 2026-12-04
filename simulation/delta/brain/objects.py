"""Object memory: what the drone has seen, and where, for this run.

ROADMAP item 7, first half. Each sighting says "a chair, this far in front of
the left lens" -- what a detector plus depth gives. The memory turns those
into a list of objects in the brain's own map frame:

    a sighting near a remembered object of the same class   -> the same object,
                                                               its position averaged
    a sighting with nothing like it nearby                   -> a new object

and an object is only trusted ("confirmed") after it has been seen several
times from places some distance apart, so one bad sighting never becomes a
piece of furniture.

Where it is: the detector's distance is good, but the drone's idea of where
it is itself (RTAB-Map) is a little off, and the error grows with how far
away the object is (a 2 degree error puts something 4 m away 14 cm out). So
near sightings count for more than far ones -- weight 1 / (0.5 + metres)^2 --
and how much the sightings disagree is kept as the object's `uncertainty`
(metres). The website uses it: two scans putting a chair 30 cm apart is not a
move when each only knows where the chair is to within 20 cm.

One object, not two: a sighting a bit too far from where the object is
remembered starts a second copy of it. Two copies are put back together when
they are the same class, close, and never both seen in the same frame -- two
real chairs side by side are almost always in the picture together; two
copies of one chair never are (one sighting only ever goes to one of them).

Sightings come from the sim's oracle detector for now (--objects oracle:
HSSD's own labels, only for what the camera can actually see). YOLOE goes in
the same place later; nothing here changes.

Positions hang off RTAB-Map's nodes, like the map's scans do (localize.py):
an object keeps the node it was first seen from and where it sits relative to
that node, so when a loop closure moves the node, the object moves with it.

Also kept: where the drone looked from (`views`), every half a metre or 30
degrees. Saved with the objects, it is what lets the website tell "the sofa is
gone" from "the drone never looked at where the sofa was" when it compares
two runs (database/import_run.py).

Numpy only: the brain may not import the sim.
"""

import json
import math
import threading
from collections import deque

import numpy as np

from delta import frames


class _Remembered:
    """One object. Its position is kept in its anchor node's frame."""

    def __init__(self, label, anchor, point, size, lens_xy, weight, distance, frame):
        self.label = label
        self.anchor = anchor            # node id, or None: `point` is in the map frame itself
        self.point = np.asarray(point, dtype=float)   # weighted mean, in the anchor's frame
        self.size = np.asarray(size, dtype=float)
        self.sightings = 1
        self.from_where = [lens_xy]     # lens positions it was seen from (a few)
        self.weight = weight            # sum of the sightings' weights
        self.scatter = 0.0              # weighted sum of squared distances from the mean (x, y)
        self.nearest = distance         # metres: the closest it was seen from
        self.frames = deque([frame], maxlen=200)   # frames it was seen in

    def take(self, here, size, weight, lens_xy, distance, frame):
        """One more sighting at `here` (in this object's anchor frame)."""
        self.sightings += 1
        total = self.weight + weight
        offset = here - self.point
        self.point = self.point + (weight / total) * offset
        self.scatter += weight * self.weight / total * float(offset[0] ** 2 + offset[1] ** 2)
        self.weight = total
        self.size = self.size + (weight / total) * (np.asarray(size, dtype=float) - self.size)
        self.nearest = min(self.nearest, distance)
        self.frames.append(frame)
        if len(self.from_where) < 8 and all(math.dist(lens_xy, p) > 0.2 for p in self.from_where):
            self.from_where.append(lens_xy)

    def uncertainty(self):
        """Metres: roughly how far out its position may be.

        How much its sightings disagreed, and never less than what one
        sighting from its nearest distance would be out by (3 cm a metre).
        """
        disagreement = math.sqrt(self.scatter / self.weight) if self.weight > 0 else 0.0
        return max(0.05, disagreement, 0.03 * self.nearest)

    def spread(self):
        """How far apart the places it was seen from are, metres."""
        points = self.from_where
        return max((math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:]), default=0.0)


def _resolve(anchor, point, node_poses):
    """A point kept relative to a node, in the map frame now."""
    if anchor is None or anchor not in node_poses:
        return np.asarray(point, dtype=float)
    pose = node_poses[anchor]
    return pose[:3, :3] @ point + pose[:3, 3]


def _relative(anchor, world_point, node_poses):
    """A map-frame point, relative to a node (the inverse of _resolve)."""
    if anchor is None or anchor not in node_poses:
        return np.asarray(world_point, dtype=float)
    pose = node_poses[anchor]
    return pose[:3, :3].T @ (np.asarray(world_point, dtype=float) - pose[:3, 3])


class ObjectMemory:
    """Every object seen this run, built up one sighting at a time.

    Settings (brain.json, "objects"):
        match_radius       metres: a sighting this close to an object of the
                           same class (plus half the object's size) is it
        confirm_sightings  seen at least this many times...
        confirm_spread     ...from places at least this many metres apart
        view_spacing       a new "looked from here" every this many metres...
        view_turn          ...or degrees of turn
    """

    def __init__(self, settings):
        self.match_radius = float(settings.match_radius)
        self.confirm_sightings = int(settings.confirm_sightings)
        self.confirm_spread = float(settings.confirm_spread)
        self.view_spacing = float(settings.view_spacing)
        self.view_turn = math.radians(float(settings.view_turn))
        self.objects = []
        self.views = []                 # (anchor, anchor_from_base) of the lens
        self._last_view = None          # (x, y, yaw) of the last view kept
        self.lock = threading.Lock()

    # -----------------------------------------------------------------
    # Taking sightings in
    # -----------------------------------------------------------------

    def add(self, sightings, fix, node_poses):
        """Takes in one frame's sightings, seen from where `fix` says the lens was.

        Args:
            sightings (list[dict]): each {"label", "xyz": [x, y, z] in the left
                camera's optical frame (x right, y down, z forward, metres),
                "size": [x, y, z] metres}.
            fix: the frame's pose (localize.Fix): pose, anchor, anchor_from_base.
            node_poses (dict): node id -> 4x4, where each node is now.

        Returns:
            int: how many of the sightings started a new object.
        """
        world_from_base = fix.pose
        world_from_optical = frames.world_from_optical(world_from_base)
        lens_xy = (float(world_from_base[0, 3]), float(world_from_base[1, 3]))
        anchor = fix.anchor if fix.anchor in node_poses else None
        frame = getattr(fix, "frame", None)
        new = 0

        with self.lock:
            self._note_view(fix, node_poses)
            taken = set()

            for sighting in sightings:
                optical = np.asarray(sighting["xyz"], dtype=float)
                distance = float(np.linalg.norm(optical))
                weight = 1.0 / (0.5 + distance) ** 2
                world = world_from_optical[:3, :3] @ optical + world_from_optical[:3, 3]
                size = np.asarray(sighting.get("size", (0.5, 0.5, 0.5)), dtype=float)
                match = self._closest(sighting["label"], world, size, node_poses, taken)

                if match is None:
                    match = _Remembered(sighting["label"], anchor, _relative(anchor, world, node_poses),
                                        size, lens_xy, weight, distance, frame)
                    self.objects.append(match)
                    new += 1
                else:
                    # Same object: average its position (in its own anchor's
                    # frame), near sightings counting for more.
                    match.take(_relative(match.anchor, world, node_poses), size, weight,
                               lens_xy, distance, frame)
                taken.add(id(match))

            new -= self._merge_copies(node_poses)

        return new

    def _closest(self, label, world, size, node_poses, taken=()):
        """The remembered object of this class nearest to `world`, if near enough.

        One frame's sightings each go to a different object (`taken`): two
        chairs in one picture are two chairs."""
        best, best_distance = None, None
        for thing in self.objects:
            if thing.label != label or id(thing) in taken:
                continue
            where = _resolve(thing.anchor, thing.point, node_poses)
            distance = math.hypot(where[0] - world[0], where[1] - world[1])
            reach = self.match_radius + 0.5 * float(max(thing.size[0], thing.size[2], size[0], size[2]))
            if distance <= reach and (best is None or distance < best_distance):
                best, best_distance = thing, distance
        return best

    def _merge_copies(self, node_poses):
        """Puts back together two copies of one object (see the top of the file).

        Returns:
            int: how many copies were merged away.
        """
        merged = 0
        i = 0
        while i < len(self.objects):
            keep = self.objects[i]
            keep_at = _resolve(keep.anchor, keep.point, node_poses)
            j = i + 1
            while j < len(self.objects):
                other = self.objects[j]
                if other.label != keep.label or set(keep.frames) & set(other.frames):
                    j += 1
                    continue
                other_at = _resolve(other.anchor, other.point, node_poses)
                reach = self.match_radius + 0.5 * float(max(keep.size[0], keep.size[2],
                                                            other.size[0], other.size[2]))
                if math.hypot(*(other_at - keep_at)[:2]) > reach:
                    j += 1
                    continue
                # Fold `other` into `keep`, weights and all
                here = _relative(keep.anchor, other_at, node_poses)
                total = keep.weight + other.weight
                offset = here - keep.point
                keep.scatter += other.scatter + keep.weight * other.weight / total * float(
                    offset[0] ** 2 + offset[1] ** 2)
                keep.point = keep.point + (other.weight / total) * offset
                keep.size = (keep.size * keep.weight + other.size * other.weight) / total
                keep.weight = total
                keep.sightings += other.sightings
                keep.nearest = min(keep.nearest, other.nearest)
                keep.frames.extend(other.frames)
                for p in other.from_where:
                    if len(keep.from_where) < 8 and all(math.dist(p, q) > 0.2 for q in keep.from_where):
                        keep.from_where.append(p)
                keep_at = _resolve(keep.anchor, keep.point, node_poses)
                del self.objects[j]
                merged += 1
            i += 1
        return merged

    def _note_view(self, fix, node_poses):
        """Keeps where the lens looked from, if it has moved or turned enough."""
        x, y, yaw = frames.planar(fix.pose)
        last = self._last_view
        if last is not None and math.hypot(x - last[0], y - last[1]) < self.view_spacing \
                and abs(frames.wrap(yaw - last[2])) < self.view_turn:
            return
        self._last_view = (x, y, yaw)
        anchor = fix.anchor if fix.anchor in node_poses else None
        if anchor is None:
            self.views.append((None, np.array(fix.pose)))
        else:
            self.views.append((anchor, frames.invert(node_poses[anchor]) @ fix.pose))

    # -----------------------------------------------------------------
    # What is known
    # -----------------------------------------------------------------

    def confirmed(self, thing):
        return thing.sightings >= self.confirm_sightings and thing.spread() >= self.confirm_spread

    def listing(self, node_poses):
        """Every object, in the map frame now, as plain dicts."""
        counts = {}
        out = []
        with self.lock:
            things = list(self.objects)
        for thing in things:
            where = _resolve(thing.anchor, thing.point, node_poses)
            counts[thing.label] = counts.get(thing.label, 0) + 1
            out.append({
                "id": f"{thing.label} {counts[thing.label]}",
                "label": thing.label,
                "x": round(float(where[0]), 3),
                "y": round(float(where[1]), 3),
                "z": round(float(where[2]), 3),
                "size": [round(float(v), 3) for v in thing.size],
                "sightings": thing.sightings,
                "uncertainty": round(thing.uncertainty(), 3),
                "spread": round(thing.spread(), 2),
                "confirmed": self.confirmed(thing),
            })
        return out

    def things(self, node_poses, limit=300):
        """For the window's map: the format its _map_marks draws."""
        return [{"id": o["id"], "xy": [o["x"], o["y"]], "confirmed": o["confirmed"], "seen": o["sightings"]}
                for o in self.listing(node_poses)[:limit]]

    def view_poses(self, node_poses):
        """Where the lens looked from, in the map frame now: [x, y, yaw] each."""
        with self.lock:
            views = list(self.views)
        out = []
        for anchor, pose in views:
            if anchor is not None and anchor in node_poses:
                pose = node_poses[anchor] @ pose
            x, y, yaw = frames.planar(pose)
            out.append([round(x, 3), round(y, 3), round(yaw, 4)])
        return out

    # -----------------------------------------------------------------
    # Saving
    # -----------------------------------------------------------------

    def save(self, path, node_poses, camera):
        """Writes objects.json: the confirmed objects, and where the drone looked from.

        Args:
            path (Path): where to write.
            node_poses (dict): where each node is now.
            camera (dict): {"hfov": degrees, "max_range": metres}, saved with
                the views so the comparison knows what each view could see.
        """
        listing = [o for o in self.listing(node_poses) if o["confirmed"]]
        data = {
            "frame": "brain map (the same frame as grid.npz)",
            "objects": [{key: o[key] for key in ("label", "x", "y", "z", "size", "sightings", "uncertainty")}
                        for o in listing],
            "views": self.view_poses(node_poses),
            "camera": camera,
        }
        partial = path.with_name(path.name + ".partial")
        partial.write_text(json.dumps(data, indent=1))
        partial.replace(path)
        return len(listing)
