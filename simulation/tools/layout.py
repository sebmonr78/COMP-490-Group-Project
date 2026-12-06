"""Fit a building's layout to the brain's wall cells.

This is the step every scanner has and DELTA's export did not: the cells are
loose evidence, and a floor plan is made of WALLS -- straight, continuous,
mostly at right angles to each other. Without it, tracing the cells gives
confetti; with it, the same data gives a plan.

Three stages, the same ones a phone's scanner runs:

    1. find the house's two main directions (most buildings have exactly
       two, 90 degrees apart -- the "Manhattan" assumption)
    2. fit straight segments to the cells, snap each to one of those two
       directions, and slide it onto the middle of the cells it came from
    3. join segments that lie on the same line, and run segments into each
       other where they nearly meet, so corners close

The method for 1 and 2 is the one already measured in ~/delta-speedtest
(plan_lab.fit_walls, after ROSE's assumption); stage 3's corners are added
here, because a plan with open corners does not split into rooms.

Everything works in grid cells and returns world metres.
"""

import math

import cv2
import numpy as np

# A segment whose direction is further than this from a main direction is
# not a wall of this building -- a curved sofa back, or noise.
SQUARE = math.radians(10)

# Joining, in metres. Segments on one line within SAME of each other are the
# same wall. A hole shorter than GAP is missing evidence; anything longer
# might be a doorway, and closing a doorway merges two rooms into one.
SAME = 0.08
GAP = 0.45

# Two segments that nearly meet are run on to their crossing point, if both
# have to be stretched less than this.
CORNER = 0.45


def main_direction(mask):
    """The house's main direction, in radians, within a quarter turn.

    Every straight run of wall votes, weighted by its length. The angles
    are multiplied by four before averaging and divided after, which is
    what makes 0 and 90 degrees the same vote rather than opposite ones.
    """
    lines = cv2.HoughLinesP(mask.astype(np.uint8) * 255, 1, np.pi / 360, 15,
                            minLineLength=12, maxLineGap=2)

    if lines is None:
        return 0.0

    angles = np.array([math.atan2(y1 - y0, x1 - x0) % (math.pi / 2)
                       for x0, y0, x1, y1 in lines[:, 0]]) * 4
    weights = np.array([math.hypot(x1 - x0, y1 - y0) for x0, y0, x1, y1 in lines[:, 0]])

    return (math.atan2(np.sum(np.sin(angles) * weights),
                       np.sum(np.cos(angles) * weights)) / 4) % (math.pi / 2)


def _raw_segments(mask, direction, min_cells):
    """Straight runs in the mask, snapped to a main direction and slid onto
    the middle of the cells under them."""
    lines = cv2.HoughLinesP(mask.astype(np.uint8) * 255, 1, np.pi / 360, 8,
                            minLineLength=int(min_cells), maxLineGap=3)

    if lines is None:
        return []

    cells = np.argwhere(mask)[:, ::-1].astype(np.float64)   # (col, row)
    found = []

    for x0, y0, x1, y1 in lines[:, 0]:
        angle = math.atan2(y1 - y0, x1 - x0)
        off = (angle - direction) % (math.pi / 2)

        if min(off, math.pi / 2 - off) > SQUARE:
            continue

        turns = round((angle - direction) / (math.pi / 2))
        theta = direction + turns * math.pi / 2
        along = np.array([math.cos(theta), math.sin(theta)])
        across = np.array([-along[1], along[0]])

        middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        half = abs(np.dot([x1 - x0, y1 - y0], along)) / 2

        # Slide the line sideways onto the cells it was found in: Hough
        # answers to the nearest pixel, the cells know better.
        relative = cells - middle
        near = (np.abs(relative @ along) <= half) & (np.abs(relative @ across) <= 2.0)
        shift = float(np.median((relative @ across)[near])) if near.sum() >= 5 else 0.0
        centre = middle + shift * across

        found.append({
            "theta": theta,
            "along": along,
            "across": across,
            "offset": float(np.dot(centre, across)),
            "span": (float(np.dot(centre, along) - half), float(np.dot(centre, along) + half)),
        })

    return found


def _join(segments, same, gap):
    """Segments on one line become one wall; holes shorter than `gap` close."""
    walls = []

    for theta in {round(segment["theta"], 3) for segment in segments}:
        group = sorted((s for s in segments if round(s["theta"], 3) == theta),
                       key=lambda s: s["offset"])
        lines = []

        for segment in group:
            if lines and abs(segment["offset"] - lines[-1][-1]["offset"]) <= same:
                lines[-1].append(segment)
            else:
                lines.append([segment])

        for line in lines:
            along, across = line[0]["along"], line[0]["across"]
            offset = float(np.median([s["offset"] for s in line]))
            spans = sorted(s["span"] for s in line)
            run = list(spans[0])

            for start, end in spans[1:]:
                if start <= run[1] + gap:
                    run[1] = max(run[1], end)
                else:
                    walls.append((run[0], run[1], offset, along, across))
                    run = [start, end]

            walls.append((run[0], run[1], offset, along, across))

    return walls


def _ends(wall):
    start, end, offset, along, across = wall
    return start * along + offset * across, end * along + offset * across


def _close_corners(walls, reach):
    """Run walls that nearly meet on to their crossing point.

    A plan whose corners are a few centimetres apart leaks: the floor
    escapes through the gap and two rooms are read as one. Only walls at
    an angle to each other can cross, and only ends are moved.
    """
    ends = [list(_ends(wall)) for wall in walls]

    for i, first in enumerate(walls):
        for j, second in enumerate(walls):
            if j <= i:
                continue

            # Parallel walls never cross.
            cross = float(np.cross(first[3], second[3]))

            if abs(cross) < 0.3:
                continue

            # Where the two lines meet: solve a + s*u = b + t*v.
            a, u = ends[i][0], first[3]
            b, v = ends[j][0], second[3]
            s = float(np.cross(b - a, v)) / cross
            meeting = a + s * u

            for k in (i, j):
                for side in (0, 1):
                    if np.linalg.norm(ends[k][side] - meeting) <= reach:
                        ends[k][side] = meeting

    return ends


def fit(mask, resolution, min_length=0.5):
    """Wall segments for a wall-cell mask, in world cell coordinates.

    Returns [( (x0, y0), (x1, y1) )] in CELLS, and the direction found.
    """
    direction = main_direction(mask)
    segments = _raw_segments(mask, direction, min_length / resolution)

    if not segments:
        return [], direction

    walls = _join(segments, SAME / resolution, GAP / resolution)
    ends = _close_corners(walls, CORNER / resolution)

    return [(tuple(a), tuple(b)) for a, b in ends], direction


def draw(ends, shape, thickness=2):
    """The fitted walls as a mask, for cutting the floor into rooms.

    Thickness is in cells: thin enough not to eat a doorway, thick enough
    that the floor cannot leak between two cells of a diagonal wall.
    """
    mask = np.zeros(shape, np.uint8)

    for a, b in ends:
        cv2.line(mask, (int(round(a[0])), int(round(a[1]))),
                 (int(round(b[0])), int(round(b[1]))), 1, thickness)

    return mask.astype(bool)


def to_world(ends, corner, resolution):
    """Cell coordinates to world metres."""
    return [
        [[round(float(corner[0] + a[0] * resolution), 3),
          round(float(corner[1] + a[1] * resolution), 3)],
         [round(float(corner[0] + b[0] * resolution), 3),
          round(float(corner[1] + b[1] * resolution), 3)]]
        for a, b in ends
    ]


def length(ends, resolution):
    """How many metres of wall were fitted."""
    return round(sum(float(np.linalg.norm(np.array(b) - np.array(a)))
                     for a, b in ends) * resolution, 1)
