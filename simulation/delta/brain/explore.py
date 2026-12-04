"""Exploring on its own: where to go next to see what it has not seen yet.

The drone is turned loose (--explore) and drives itself round the house
until there is nothing left it can reach and has not seen. Frontier
exploration, the usual way a robot vacuum or a rover maps a place:

    frontier   seen free floor right next to floor nobody has seen yet. Every
               unseen part of the house that can be reached is reached
               across one.
    goal       the middle of a stretch of frontier. The nearest one it can
               plan a route to (planner.py, on its own map) is driven to.
    look       once at the start, and on arriving somewhere at least
               look_spacing metres from every earlier look, the drone turns a
               full circle on the spot, so the cameras see the whole room.
               Not at every goal: most goals are a step or two from the last
               one, and turning round there again sees nothing new.
    done       no frontier left that it can reach, or out of time.

Why frontiers rather than a fixed pattern (lawnmower rows, wall following):
the drone does not know the floor plan, and a frontier is by definition the
edge of what it does not know, so each trip pays off in new map. The nearest
long stretch is chosen first -- long ones are doorways and open floor, short
ones are slivers round furniture -- so it finishes a room before crossing the
house, without zig-zagging between scraps.

Walls. Routes keep to floor it has actually SEEN, with room to spare
(`clearance`): a route across unseen floor is how it drove into walls it had
not seen yet. The route is planned again every replan_seconds on the map as
it is then, so a wall that comes into view on the way is driven round. And
when the window reports a bump (the drone pushed and did not move), that spot
is marked blocked and the goal is given up at once: it backs off and goes
somewhere else rather than pushing into the corner.

Coming back. When the brain starts from an earlier scan's memory, it is
given the spots that scan turned round at (`revisit`). Once RTAB-Map has
recognised where it is on the old map -- until then it turns round on the
spot, which is what lets it recognise somewhere -- it goes back to each of
them, nearest first, and turns round there again: the same views as last
time, so whatever moved is seen. Then it explores whatever is still unseen.

A goal that cannot be planned to, or that the drone stops getting closer to,
is given up and not tried again; a goal it reached is not gone back to even
if a sliver of unknown floor stays there (under a bed, behind a plant). Both
stop it circling for ever.

This decides where to go. The window drives the route, as it follows any
route of the brain's (its autopilot), and does the turning on the spot when
asked, then says so ("looked").
"""

import math
import threading
import time

import cv2
import numpy as np

from delta.brain import navmap as navmap_module
from delta.brain import planner


class Explorer:
    """The exploring state: what it is doing, where it is going, what it gave up on.

    Settings (brain.json, "exploration"):
        min_frontier    metres: a frontier shorter than this is noise, not a way on
        reach           metres: a goal counts as reached this close
        give_up_after   seconds without getting 0.25 m closer to the goal
        avoid_radius    metres round a reached or given-up goal not to try again
        candidates      how many of the nearest goals to try to plan to each time
        max_minutes     stop exploring after this long, whatever is left
        look_spacing    metres: no look-around this close to an earlier one
        clearance       metres kept from anything solid (more than for driving by hand)
        replan_seconds  how often the route is planned again on the newer map
        prefer_long     metres of distance a metre of frontier is worth (up to 3 m)
        bump_radius     metres round a bump marked blocked
    """

    def __init__(self, settings):
        self.min_frontier = float(settings.min_frontier)
        self.reach = float(settings.reach)
        self.give_up_after = float(settings.give_up_after)
        self.avoid_radius = float(settings.avoid_radius)
        self.candidates = int(settings.candidates)
        self.max_seconds = 60.0 * float(settings.max_minutes)
        self.look_spacing = float(settings.look_spacing)
        self.clearance = float(settings.clearance)
        self.replan_seconds = float(settings.replan_seconds)
        self.prefer_long = float(settings.prefer_long)
        self.bump_radius = float(settings.bump_radius)

        self.phase = "look"             # look, travel, done
        self.look = 1                   # which look-around the window is to do
        self.goal = None                # (x, y) being driven to
        self.avoid = []                 # goals reached or given up
        self.reached = 0
        self.frontiers = None           # how many stretches of frontier are left
        self.message = "Looking around."
        self.started = time.monotonic()
        self._best = None               # (distance to goal, when) closest it got
        self._planned_at = 0.0
        self.looks = []                 # where it turned round
        self.revisit = []               # where the last scan turned round, still to go back to
        self._revisiting = False        # the current goal is one of those
        self.bumps = []                 # where it bumped into something
        self.lock = threading.Lock()

    # -----------------------------------------------------------------
    # The window's side
    # -----------------------------------------------------------------

    def looked(self, look):
        """The window finished turning round for look-around number `look`."""
        with self.lock:
            if self.phase == "look" and int(look) == self.look:
                self.phase = "choose"

    def wait_for_map(self):
        """An old map is loaded and not recognised yet: keep turning round on the spot."""
        with self.lock:
            if self.phase == "choose":
                self.look += 1
                self.phase = "look"
            self.message = "Looking for somewhere I recognise on the old map."

    def forget_revisits(self):
        """The old map was never recognised: its spots mean nothing in this one."""
        with self.lock:
            self.revisit = []

    def saved(self):
        """For explore.json: where it turned round, and old spots it never got back to."""
        with self.lock:
            return {"looks": [list(map(float, p)) for p in self.looks + self.revisit]}

    def bumped(self, xy):
        """The window says the drone pushed into something at `xy` (map, just ahead of it)."""
        with self.lock:
            self.bumps.append(tuple(xy))
            if self.phase == "travel" and self.goal is not None:
                self.avoid.append(self.goal)
                self.goal = None
                self.phase = "choose"
                self.message = "Bumped into something; going somewhere else."

    def report(self):
        """For the state the brain publishes: what the window needs to drive."""
        with self.lock:
            return {
                "phase": "look" if self.phase == "look" else
                         "done" if self.phase == "done" else "travel",
                "look": self.look,
                "goal": None if self.goal is None else [round(v, 2) for v in self.goal],
                "reached": self.reached,
                "frontiers": self.frontiers,
                "revisit": len(self.revisit),
                "message": self.message,
                "minutes": round((time.monotonic() - self.started) / 60.0, 1),
            }

    # -----------------------------------------------------------------
    # Deciding
    # -----------------------------------------------------------------

    def step(self, grid, nav_settings, body_xy, radius):
        """One decision. Returns a new route's points, [] to clear it, or None to keep it.

        Args:
            grid: the occupancy grid (occupancy.py), or None if nothing is mapped.
            nav_settings: brain.json "navigation".
            body_xy (tuple): where the drone's middle is, in the map.
            radius (float): the drone's radius.
        """
        with self.lock:
            phase = self.phase

        if phase == "done" or grid is None or body_xy is None:
            return None

        if time.monotonic() - self.started > self.max_seconds:
            return self._finish(f"Stopped exploring after {self.max_seconds / 60.0:.0f} minutes.")

        if phase == "look":
            return None

        if phase == "travel":
            return self._travel(grid, nav_settings, body_xy, radius)

        return self._choose(grid, nav_settings, body_xy, radius)

    def _nav(self, grid, nav_settings, body_xy, radius):
        """The navigation map for exploring: seen floor only, wide of walls, bumps blocked."""
        settings = type(nav_settings)(nav_settings)
        settings["clearance"] = max(float(nav_settings.clearance), self.clearance)
        settings["comfort"] = max(float(nav_settings.comfort), settings["clearance"] + 0.2)
        settings["unknown_fringe"] = 0.1          # just enough to reach a frontier's edge
        nav = navmap_module.build(grid, settings, wearer_xy=body_xy, wearer_radius=radius)

        if nav is not None:
            for bump in list(self.bumps):
                cell = nav.to_cell(bump)
                if cell is not None:
                    disk = np.zeros(nav.blocked.shape, np.uint8)
                    cv2.circle(disk, (cell[1], cell[0]), int(round(self.bump_radius / nav.resolution)), 1, -1)
                    nav.blocked |= disk.astype(bool)
        return nav

    def _travel(self, grid, nav_settings, body_xy, radius):
        distance = math.dist(body_xy, self.goal)
        now = time.monotonic()

        if distance <= self.reach:
            here = tuple(body_xy)
            look = self._revisiting or all(math.dist(here, before) >= self.look_spacing
                                           for before in self.looks)
            with self.lock:
                self.avoid.append(self.goal)
                self.reached += 1
                self.goal = None
                if look:
                    self.looks.append(here)
                    self.look += 1
                    self.phase = "look"
                    self.message = "Arrived somewhere new; looking around."
                else:
                    self.phase = "choose"
                    self.message = "Arrived."
            return []

        # The map has grown since the route was planned: plan it again, so a
        # wall seen on the way is driven round, not into.
        if now - self._planned_at >= self.replan_seconds:
            self._planned_at = now
            nav = self._nav(grid, nav_settings, body_xy, radius)
            points = planner.plan(nav, body_xy, self.goal, near=(0.0, self.reach * 0.75)) if nav else None
            if not points:
                with self.lock:
                    self.avoid.append(self.goal)
                    self.goal = None
                    self.phase = "choose"
                    self.message = "The way there is blocked; trying somewhere else."
                return []
            return points

        if self._best is None or distance < self._best[0] - 0.25:
            self._best = (distance, now)
        elif now - self._best[1] > self.give_up_after:
            with self.lock:
                self.avoid.append(self.goal)
                self.goal = None
                self.phase = "choose"
                self.message = "Could not get there; trying somewhere else."
            return []

        return None

    def _choose(self, grid, nav_settings, body_xy, radius):
        if not self.looks:
            self.looks.append(tuple(body_xy))      # the look-around it started with

        nav = self._nav(grid, nav_settings, body_xy, radius)
        if nav is None:
            return None

        # Back to where the last scan looked round, before anything new
        while self.revisit:
            spot = min(self.revisit, key=lambda p: math.dist(p, body_xy))
            with self.lock:
                self.revisit.remove(spot)
            if math.dist(spot, body_xy) <= self.reach:
                continue
            points = planner.plan(nav, body_xy, spot, near=(0.0, 0.4))
            if points:
                with self.lock:
                    self.goal = tuple(points[-1])
                    self.phase = "travel"
                    self.message = (f"Re-checking a spot from the last scan "
                                    f"({len(self.revisit)} more after this).")
                self._revisiting = True
                self._best = None
                self._planned_at = time.monotonic()
                return points

        self._revisiting = False
        goals = frontier_goals(grid, nav, self.min_frontier)
        goals = [g for g in goals if all(math.dist(g[:2], a) > self.avoid_radius for a in self.avoid)]
        self.frontiers = len(goals)

        if not goals:
            return self._finish("Explored everything I can reach.")

        # Nearest first, but a long stretch (a doorway, open floor) counts as
        # nearer than a sliver round a chair leg.
        goals.sort(key=lambda g: math.dist(g[:2], body_xy) - self.prefer_long * min(g[2], 3.0))

        for goal in goals[:self.candidates]:
            points = planner.plan(nav, body_xy, goal[:2], near=(0.0, 0.4))
            if points:
                with self.lock:
                    self.goal = tuple(points[-1])
                    self.phase = "travel"
                    self.message = f"Exploring: {math.dist(body_xy, self.goal):.1f} m to the next unseen area."
                self._best = None
                self._planned_at = time.monotonic()
                return points
            self.avoid.append(goal[:2])       # no way there now: don't keep trying

        return None

    def _finish(self, message):
        with self.lock:
            self.phase = "done"
            self.goal = None
            self.message = message
        return []


def frontier_goals(grid, nav, min_frontier):
    """Goals at the frontiers of what the grid has seen.

    Args:
        grid: the occupancy grid.
        nav (navmap.NavMap): built from it (the same window of cells).
        min_frontier (float): metres; shorter stretches are left out.

    Returns:
        list[tuple]: (x, y, length in metres) for each stretch, its goal the
        frontier cell nearest the stretch's middle.
    """
    r0, c0 = nav.offset
    rows, cols = nav.blocked.shape
    logodds = grid.logodds[r0:r0 + rows, c0:c0 + cols]

    free = logodds < grid.free_below
    unknown = ~free & ~(logodds > grid.occupied_above)

    # Free cells with an unknown cell beside them (up, down, left or right),
    # where the drone fits.
    beside_unknown = cv2.dilate(unknown.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    frontier = free & beside_unknown & ~nav.blocked

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(frontier.astype(np.uint8), connectivity=8)
    smallest = max(1, int(round(min_frontier / nav.resolution)))
    goals = []

    for label in range(1, count):
        size = stats[label, cv2.CC_STAT_AREA]
        if size < smallest:
            continue
        cells_r, cells_c = np.nonzero(labels == label)
        middle_c, middle_r = centroids[label]
        nearest = int(np.argmin((cells_r - middle_r) ** 2 + (cells_c - middle_c) ** 2))
        x, y = nav.to_world(cells_r[nearest], cells_c[nearest])
        goals.append((float(x), float(y), size * nav.resolution))

    return goals
