"""Exploring: go and look where the map is not sure.

A cell the map is not sure about -- never seen, or seen too little to call
free or occupied -- next to floor it knows is free is on the frontier: from
there, a look settles it. Frontier cells are grouped into patches; the
patch with the most of it for the least driving is where the drone goes
next, and there it turns to face it (round once only where it starts). A
patch no route reaches is set aside, and tried
once more when nothing else is left. Done when nothing reachable is left
unsure: then home, saying what it could not reach.

Everything here is the brain's own: its map, its position, its routes. The
drone (the window's autopilot) only follows the route, and turns on the
spot when the route says to look.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from delta.brain import planner
from delta.brain.occupancy import FREE, UNKNOWN


@dataclass
class Patch:
    xy: tuple                       # world x, y of the frontier cell nearest its middle
    cells: int                      # how many frontier cells


def frontier(classes, origin, resolution, min_cells):
    """The frontier's patches: free cells next to unsure ones, grouped."""
    unsure = (classes == UNKNOWN).astype(np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    edge = (classes == FREE) & cv2.dilate(unsure, cross).astype(bool)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
    patches = []

    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] < min_cells:
            continue

        # The patch's own cell nearest its middle: the middle of a curved
        # patch can be off it.
        c0, r0 = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
        rows, cols = np.nonzero(labels[r0:r0 + stats[k, cv2.CC_STAT_HEIGHT], c0:c0 + stats[k, cv2.CC_STAT_WIDTH]] == k)
        i = int(np.argmin((cols + c0 - centres[k][0]) ** 2 + (rows + r0 - centres[k][1]) ** 2))
        xy = (np.array([cols[i] + c0, rows[i] + r0], np.float64) + 0.5) * resolution + origin
        patches.append(Patch((float(xy[0]), float(xy[1])), int(stats[k, cv2.CC_STAT_AREA])))

    return patches


@dataclass
class Explorer:
    """One exploration, from start to back home. step() is called a few
    times a second; it says what it is doing and hands back the route to
    follow (or None to keep the one it has)."""

    settings: object
    home: tuple
    radius: float = None            # only patches this near home: a nearby check from a stop on a route
    look_first: bool = True         # round once where it starts (a stop on a route has just done so)
    phase: str = "look"             # look, go, home, done
    target: tuple = None            # where the route ends
    patch: tuple = None             # the unsure place it goes to look at
    face: tuple = None              # looking: turn to face this; None: all the way round
    turned: float = 0.0
    last_yaw: float = None
    facing_since: float = None
    looked: list = field(default_factory=list)          # where it has looked
    rounds: list = field(default_factory=list)          # where it has looked all the way round
    unreachable: list = field(default_factory=list)     # patches set aside: (x, y), and places by then
    best: float = math.inf          # nearest it has got to the target...
    best_at: float = 0.0            # ...and when
    places: int = 0

    def __post_init__(self):
        self.rounds.append(tuple(self.home))        # it starts by looking round (or just has)

        if not self.look_first:
            self.turned = math.inf

    def step(self, classes, origin, resolution, nav, here, yaw, now):
        """(things to say, new route or None). `nav(strict=True)` makes the
        navigation map when called (only needed when there is a route to
        plan): strict, the body must fit on seen floor."""
        s = self.settings

        if self.phase == "look":
            if self.last_yaw is not None:
                self.turned += abs(math.atan2(math.sin(yaw - self.last_yaw), math.cos(yaw - self.last_yaw)))
            self.last_yaw = yaw

            # Round once where it starts. At a place: the unsure patch in view
            # for half a second -- it drove up looking that way already; a full
            # turn at every stop was most of the time spent.
            if self.face is None:
                done = self.turned >= math.radians(float(s.look_degrees))
            else:
                off = math.atan2(self.face[1] - here[1], self.face[0] - here[0]) - yaw
                facing = abs(math.atan2(math.sin(off), math.cos(off))) < math.radians(float(s.facing_degrees))
                self.facing_since = (self.facing_since or now) if facing else None
                done = (self.facing_since is not None and now - self.facing_since >= 0.5) \
                    or self.turned >= math.radians(float(s.look_degrees))

            if not done:
                return [], None

            self.looked.append(tuple(here))
            return self._next(classes, origin, resolution, nav, here, yaw, now)

        if self.phase in ("go", "home"):
            gap = math.dist(here, self.target)

            if gap < self.best - 0.1:
                self.best, self.best_at = gap, now

            if gap <= float(s.arrive):
                if self.phase == "home":
                    self.phase = "done"
                    return [self._summary("Back home.")], planner_route([here], here, "home")
                return self._look(here)

            # Settled from afar on the way there -- often just by turning
            # towards it: on to the next, from here.
            if self.phase == "go" and not self._unsure_near(classes, origin, resolution, self.patch):
                self.looked.append(tuple(self.patch))
                said, route = self._next(classes, origin, resolution, nav, here, yaw, now)
                return [f"Seen it from {math.dist(here, self.patch):.1f} m."] + said, route

            if now - self.best_at > float(s.stuck_seconds):
                if self.phase == "home":
                    self.phase = "done"
                    return [self._summary(f"Stuck {gap:.1f} m from home.")], planner_route([here], here, "stuck")
                self.unreachable.append((self.patch, self.places))
                said, route = self._next(classes, origin, resolution, nav, here, yaw, now)
                return [f"Stuck on the way ({gap:.1f} m to go); setting that place aside."] + said, route

        return [], None

    # -----------------------------------------------------------------

    def _look(self, here):
        """Somewhere new (look_spacing from every look round so far): round
        once, which settles all a look from here can. Near one: face the
        patch only. Turning to one patch, then back to another behind, then
        back again, was how most of the time went."""
        self.phase, self.turned, self.last_yaw, self.facing_since = "look", 0.0, None, None
        new = all(math.dist(here, q) > float(self.settings.look_spacing) for q in self.rounds)
        self.face = None if new else self.patch

        if new:
            self.rounds.append(tuple(here))

        return [], planner_route([here], here, "looking", look=True, face=self.face)

    def _next(self, classes, origin, resolution, nav, here, yaw, now):
        """Plan to the best reachable unsure patch -- the most of it for the
        least driving and turning -- or home."""
        s = self.settings
        near = float(s.looked_radius)
        patches = [p for p in frontier(classes, origin, resolution, int(s.min_patch_cells))
                   if all(math.dist(p.xy, q) > near for q in self.looked)]
        # Set aside only for a while: some places on, the map has grown and a
        # way there may have opened. Given up on for good, 33 were, and it
        # went home with most of the house not seen.
        recent = [q for q, at in self.unreachable if self.places - at < int(s.retry_after)]
        todo = sorted((p for p in patches if all(math.dist(p.xy, q) > near for q in recent)),
                      key=lambda p: math.dist(p.xy, here))

        # A nearby check: nothing further than the radius from where it began.
        if self.radius is not None:
            todo = [p for p in todo if math.dist(p.xy, self.home) <= self.radius]

        # The nearest few planned, the best of them taken: size over route
        # length (plus 2 m, so a scrap next door does not beat a doorway a
        # little further on), a half-turn to start it counted as 2 m more --
        # it cannot drive sideways, and turning on the spot was half the time.
        navigation = nav()
        planned = []

        for patch in todo[:int(s.candidates)]:
            points = planner.plan(navigation, here, patch.xy, near=(0.0, float(s.reach))) \
                if navigation is not None else None

            if points and self.radius is not None and planner.length(points) > 2.0 * self.radius:
                continue                                    # near as the crow flies, a long way round

            if points:
                first = points[1] if len(points) > 1 else patch.xy
                heading = math.atan2(first[1] - here[1], first[0] - here[0])
                turn = abs(math.atan2(math.sin(heading - yaw), math.cos(heading - yaw)))
                cost = planner.length(points) + 2.0 + 2.0 * turn / math.pi
                planned.append((patch.cells * resolution / cost, patch, points))
            else:
                self.unreachable.append((patch.xy, self.places))

        if planned:
            _, patch, points = max(planned, key=lambda p: p[0])
            self.places += 1
            self.phase, self.target, self.patch = "go", tuple(points[-1]), patch.xy
            self.best, self.best_at = math.dist(here, self.target), now
            return [f"Exploring: an unsure place {planner.length(points):.1f} m away, {patch.cells * resolution:.1f} m "
                    f"of it ({len(todo) - 1} more)."], planner_route(points, patch.xy, "an unsure place")

        # Home over seen floor if it can; over the usual map if not.
        points = None
        for navigation in (navigation, nav(False)):
            if navigation is not None and not points:
                points = planner.plan(navigation, here, self.home, near=(0.0, 0.3))
        self.phase, self.target = "home", tuple(points[-1]) if points else tuple(self.home)
        self.best, self.best_at = math.dist(here, self.target), now
        first = "Explored: nothing I can reach is left unsure. Going home." if self.radius is None else \
            f"Checked nearby ({self.radius:g} m): nothing I can reach is left unsure. Going back."
        return [self._summary(first)], planner_route(points or [here], self.home, "home")

    def _unsure_near(self, classes, origin, resolution, xy):
        """Any unsure cell within reach of a spot still?"""
        r = max(1, int(round(float(self.settings.reach) / resolution)))
        col, row = np.floor((np.asarray(xy) - origin) / resolution).astype(int)
        window = classes[max(row - r, 0):row + r + 1, max(col - r, 0):col + r + 1]
        return bool((window == UNKNOWN).any())

    def _summary(self, first):
        text = f"{first} Looked at {len(self.looked)} places."
        recent = [q for q, at in self.unreachable if self.places - at < int(self.settings.retry_after)]
        if recent:
            spots = ", ".join(f"({x:+.1f}, {y:+.1f})" for x, y in recent[:6])
            text += f" Could not reach {len(recent)}: {spots}."
        return text


def planner_route(points, target, label, look=False, face=None):
    """What the loop keeps as its route (loop.Route's fields)."""
    return {"points": [tuple(p) for p in points], "target": tuple(target), "label": label, "look": look,
            "face": None if face is None else tuple(face)}
