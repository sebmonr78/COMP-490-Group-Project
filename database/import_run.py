"""Saving a finished simulation run into the database.

A DELTA run leaves a "memory" folder behind (see simulation/delta/brain/loop.py).
The map files are not in it directly but in a folder for the scene and the pose
source, for example memory/102816036/rtabmap/:

    grid.npz     the 2D map: three layers, with its resolution and origin inside
    replica.ply  the 3D replica (only written by the final save)
    meta.json    scene, pose source, saved time

(Starting a run with --fresh, which the website does, moves the earlier map to
a folder ending in .previous. Those are never saved.)

import_run() turns one of those folders into rows for one user:

    Session      one row, on the user's drone, from the run's start to its end
    File         one row each for grid.npz, replica.ply and map.png (type 'map_export')
    MapRecord    the map's resolution (metres per cell) and origin
    ObjectRecord the objects the drone trusted this run (objects.json, see below)
    ChangeRecord what is different from the user's previous saved map (see below)

map.png is a small picture of the map for the dashboard, drawn here from the
"solid" layer of grid.npz (the map as you would draw it: walls, tables and
sofas solid). Drawing it is best effort: a map that can't be drawn is still saved.

The files are copied out of the run's folder first, because the website reuses
that folder for the next run.

Objects. A run that tracked objects also leaves objects.json: each trusted
object (label and position, in the same frame as grid.npz) and the places the
drone looked from. Each becomes an ObjectRecord, and they are compared with
the previous scan's (compare_objects()):

    same label, within SAME_PLACE metres     not changed
    same label, further but within MOVE_LIMIT "moved"
    in the last scan, not found now          "disappeared" -- but only if this
                                             run really looked at that spot
    found now, not in the last scan          "appeared" -- but only if the last
                                             run really looked at that spot

"Really looked" means one of the run's viewpoints had the spot in its field
of view, within range, with seen free floor most of the way and nothing solid
in between (on that run's own map). Without that check, every corner the
drone skipped this time would be reported as emptied.

Changes are worked out here instead, by comparing the new map with the same
user's previous saved map (find_changes()). The first scan has nothing to be
compared with, so it is the baseline and gets no changes. Only cells that
both maps have seen are compared: free floor that is now solid "appeared",
solid that is now free "disappeared". Nearby cells are grouped into one change,
and specks and thin lines (a wall that moved a cell between two scans) are
ignored. Two maps are only compared when they line up, meaning the same
resolution, size and origin (the origin is where the drone started), because
otherwise every wall would look like a change. Like the picture, this is best
effort: if comparing fails, the scan is still saved, just without changes.

Scans saved before this existed were never compared. compare_saved_scans() does
that for all of them in one go (and again, with redo=True, after the sizes
below are changed):

    python import_run.py compare [--redo]

Everything is read with the standard library, so the app needs no numpy or
Pillow. An .npz is a zip of .npy files, and a PNG is a few small chunks.

    import import_run
    session_id = import_run.import_run(user_id, memory_folder, started_at, ended_at)
"""

import array
import ast
import json
import math
import shutil
import struct
import sys
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import db

MAP_FILE = "grid.npz"
REPLICA_FILE = "replica.ply"
PICTURE_FILE = "map.png"
PICTURE_BOUNDS_FILE = "map.json"     # where map.png sits in the map, for drawing changes on it
SAVED_FOLDER = "saved_runs"      # next to the database file; not committed
CLOCK_SLACK = 2                  # seconds the map's file time may be older than the run's start

# The same thresholds the simulation uses (simulation/config/brain.json,
# occupancy.free_below and occupied_above): a cell is free below the first,
# solid above the second, and not seen yet in between.
FREE_BELOW = -0.4
OCCUPIED_ABOVE = 1.2

PICTURE_MARGIN = 10              # cells of "not seen" shown around the explored part
PICTURE_WIDTH = 700              # about this many pixels across (whole-number zoom)
NOT_SEEN, FREE, SOLID = 0, 1, 2
COLOURS = {NOT_SEEN: b"\xd9\xdb\xe0", FREE: b"\xff\xff\xff", SOLID: b"\x1f\x29\x37"}

# Comparing two maps. These are first guesses; check them against real runs.
ALIGN_TOLERANCE = 0.25           # two origins line up if they are within this part of a cell
MIN_CHANGE_CELLS = 12            # a change smaller than this (12 cells is about 17 x 17 cm) is a speck
MAX_CHANGES = 30                 # keep the biggest ones; a long list means the maps are off, not the house

# Comparing objects (compare_objects()). First guesses too.
OBJECTS_FILE = "objects.json"
SAME_PLACE = 0.5                 # metres: an object this close to where it was has not moved
MOVE_SIGMAS = 3.0                # ...nor one closer than this many times the two positions' uncertainty
LOCAL_RADIUS = 3.0               # metres: neighbours whose shift is drift, not a move (compare_objects())
ALIGN_INLIER = 0.4               # metres: lining two scans up, a pair this close after is "the same"
ALIGN_MAX_TURN = 15.0            # degrees, and...
ALIGN_MAX_SHIFT = 2.0            # ...metres: more than this between two scans is not drift
ALIGN_MIN_OBJECTS = 3            # fewer objects in common than this: the scans are not lined up
MOVE_LIMIT = 6.0                 # further than this it is one gone and another new, not one moved
LOOK_MIN = 0.3                   # a viewpoint closer than this to a spot can't judge it
CLEAR_FRACTION = 0.7             # at least this much of the line to a spot must be seen free floor
NEAR_AN_OBJECT = 1.0             # a map change this close to an object's change is that change

# A run that tracked objects also keeps the brain's whole memory with its scan
# (the RTAB-Map database included), so the next self-driving run can start
# from it: recognise the house, re-check the same spots (restore_last_scan()).
MEMORY_FOLDER = "memory"
NOT_KEPT = (".partial", ".log", ".unrecognised", ".ply")   # scratch, logs, and the .ply copied above


def saved_runs_dir():
    """Where copies of saved maps go: a saved_runs folder next to the database file."""
    return Path(db.db_path()).resolve().parent / SAVED_FOLDER


def find_map_folder(memory_dir):
    """The folder inside a run's memory folder that holds the map.

    DELTA writes it to memory/<scene>/<pose source>/, so that is looked at
    first, but a map directly in memory/ or in memory/<scene>/ is found too.
    Folders ending in .previous (the map of the run before, kept by --fresh)
    are skipped.

    Args:
        memory_dir (Path): the run's memory folder.

    Returns:
        Path | None: the folder with the newest grid.npz in it, or None if
        there is no map anywhere in there.
    """
    memory_dir = Path(memory_dir)
    if not memory_dir.is_dir():
        return None

    def folders_in(folder):
        return [p for p in sorted(folder.iterdir())
                if p.is_dir() and not p.name.endswith(".previous")]

    candidates = [memory_dir]
    for scene in folders_in(memory_dir):
        candidates.append(scene)
        candidates.extend(folders_in(scene))

    with_a_map = [c for c in candidates if (c / MAP_FILE).is_file()]
    if not with_a_map:
        return None
    return max(with_a_map, key=lambda c: (c / MAP_FILE).stat().st_mtime)


def read_array(npz_path, name):
    """Reads one float array out of a .npz file, with no numpy needed.

    An .npz is a zip of .npy files, and an .npy is a short header followed by
    the raw numbers.

    Args:
        npz_path (Path): the .npz file.
        name (str): the array's name, e.g. "solid_layer".

    Returns:
        tuple[array.array, tuple]: the numbers, flat and row by row, and the
        array's shape, e.g. (1200, 1200). A single number has shape ().

    Raises:
        ValueError: the array is not a plain little-endian float array.
        KeyError, zipfile.BadZipFile, OSError: the name or file is not there.
    """
    with zipfile.ZipFile(npz_path) as archive:
        data = archive.read(name + ".npy")

    if data[:6] != b"\x93NUMPY":
        raise ValueError(f"{name}.npy is not a numpy array")
    if data[6] == 1:
        header_length, start = struct.unpack("<H", data[8:10])[0], 10
    else:
        header_length, start = struct.unpack("<I", data[8:12])[0], 12

    header = ast.literal_eval(data[start:start + header_length].decode("latin1").strip())
    kinds = {"<f8": "d", "<f4": "f"}
    if header["descr"] not in kinds or header["fortran_order"]:
        raise ValueError(f"{name}.npy holds {header['descr']}, not plain floats")

    values = array.array(kinds[header["descr"]])
    values.frombytes(data[start + header_length:])
    if sys.byteorder == "big":
        values.byteswap()                 # the file is little-endian
    shape = tuple(header["shape"])
    expected = 1
    for size in shape:
        expected *= size
    if len(values) != expected:
        raise ValueError(f"{name}.npy is cut short")
    return values, shape


def read_floats(npz_path, name):
    """A small float array out of a .npz as a list: one number, or an origin's two."""
    return list(read_array(npz_path, name)[0])


def png_bytes(width, height, rows):
    """A PNG file from rows of RGB bytes (8 bits a colour, no filtering).

    Args:
        width, height (int): size in pixels.
        rows (list[bytes]): `height` rows of `width * 3` bytes each.

    Returns:
        bytes: the whole .png file.
    """
    def chunk(kind, body):
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + row for row in rows)       # each row starts with filter type 0
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def classify_cells(values):
    """Turns a layer's numbers into NOT_SEEN, FREE or SOLID, one byte per cell.

    Args:
        values (array.array): a layer of grid.npz, flat.

    Returns:
        bytearray: the same length as `values`.
    """
    cells = bytearray(len(values))
    for index, value in enumerate(values):
        if value < FREE_BELOW:
            cells[index] = FREE
        elif value > OCCUPIED_ABOVE:
            cells[index] = SOLID
    return cells


def draw_map(grid_path):
    """A picture (PNG) of a saved map: grey not seen, white free floor, dark solid.

    Draws the "solid" layer, cropped to the part the drone explored plus a
    small margin (the grid itself covers 60 m), zoomed in by a whole number
    so it is about PICTURE_WIDTH pixels across. Up in the picture is +y.

    Args:
        grid_path (Path): a grid.npz.

    Returns:
        bytes | None: the .png file, or None if nothing was seen yet.

    Raises:
        ValueError, KeyError, zipfile.BadZipFile, OSError: the layer is missing
        or not what the simulation writes.
    """
    values, shape = read_array(grid_path, "solid_layer")
    if len(shape) != 2:
        raise ValueError("solid_layer is not a grid")
    rows, columns = shape

    cells = classify_cells(values)
    crop = _seen_crop(cells, rows, columns)
    if crop is None:
        return None
    first_row, last_row, first_column, last_column = crop
    width, height = last_column - first_column + 1, last_row - first_row + 1
    zoom = max(1, PICTURE_WIDTH // max(width, height))

    picture_rows = []
    for row in range(last_row, first_row - 1, -1):      # +y up: the highest row is drawn first
        line = b"".join(COLOURS[cell] * zoom
                        for cell in cells[row * columns + first_column:row * columns + last_column + 1])
        picture_rows.extend([line] * zoom)
    return png_bytes(width * zoom, height * zoom, picture_rows)


def picture_bounds(grid_path):
    """Where draw_map()'s picture sits in the map: its edges, in metres.

    The dashboard draws the changes over the picture with these: x0 is the
    picture's left edge, x1 its right, y0 its bottom and y1 its top (+y is up).

    Returns:
        dict | None: {"x0", "y0", "x1", "y1"}, or None if nothing was seen.
    """
    values, shape = read_array(grid_path, "solid_layer")
    if len(shape) != 2:
        raise ValueError("solid_layer is not a grid")
    crop = _seen_crop(classify_cells(values), *shape)
    if crop is None:
        return None
    first_row, last_row, first_column, last_column = crop
    resolution = read_floats(grid_path, "resolution")[0]
    origin_x, origin_y = read_floats(grid_path, "origin")[:2]
    return {"x0": round(origin_x + first_column * resolution, 4),
            "x1": round(origin_x + (last_column + 1) * resolution, 4),
            "y0": round(origin_y + first_row * resolution, 4),
            "y1": round(origin_y + (last_row + 1) * resolution, 4)}


def _seen_crop(cells, rows, columns):
    """The rows and columns the picture shows: what was seen, plus PICTURE_MARGIN.

    Returns:
        tuple | None: (first_row, last_row, first_column, last_column), or None.
    """
    first_row = first_column = None
    last_row = last_column = None
    for row in range(rows):
        line = cells[row * columns:(row + 1) * columns]
        if line.count(NOT_SEEN) == columns:
            continue
        seen = [i for i, cell in enumerate(line) if cell != NOT_SEEN]
        if first_row is None:
            first_row = row
        last_row = row
        first_column = seen[0] if first_column is None else min(first_column, seen[0])
        last_column = seen[-1] if last_column is None else max(last_column, seen[-1])
    if first_row is None:
        return None
    return (max(0, first_row - PICTURE_MARGIN), min(rows - 1, last_row + PICTURE_MARGIN),
            max(0, first_column - PICTURE_MARGIN), min(columns - 1, last_column + PICTURE_MARGIN))


def saved_picture_bounds(folder):
    """A saved scan's picture bounds: from its map.json, worked out (and kept) if missing.

    Args:
        folder (Path): the scan's saved folder (saved_runs/session-N).

    Returns:
        dict | None: picture_bounds(), or None if the scan has no map.
    """
    folder = Path(folder)
    kept = folder / PICTURE_BOUNDS_FILE
    try:
        return json.loads(kept.read_text())
    except (OSError, ValueError):
        pass
    if not (folder / MAP_FILE).is_file():
        return None
    try:
        bounds = picture_bounds(folder / MAP_FILE)
    except Exception:
        return None
    if bounds:
        try:
            kept.write_text(json.dumps(bounds))
        except OSError:
            pass
    return bounds


def maps_line_up(first, second):
    """True if two maps use the same cells, so their cells can be compared one to one.

    Args:
        first, second (tuple): (resolution, origin_x, origin_y) of each map,
            as in MapRecord.

    Returns:
        bool: same resolution, and origins no more than ALIGN_TOLERANCE of a
        cell apart.
    """
    (resolution, first_x, first_y), (other, second_x, second_y) = first, second
    if abs(resolution - other) > 1e-9:
        return False
    limit = ALIGN_TOLERANCE * resolution
    return abs(first_x - second_x) <= limit and abs(first_y - second_y) <= limit


def clusters(cells):
    """Groups cells that touch (sideways or diagonally) into separate regions.

    Args:
        cells (set[tuple]): (row, column) of each cell.

    Returns:
        list[list[tuple]]: one list of cells per region.
    """
    left = set(cells)
    regions = []
    while left:
        start = left.pop()
        region, queue = [start], [start]
        while queue:
            row, column = queue.pop()
            for next_row in (row - 1, row, row + 1):
                for next_column in (column - 1, column, column + 1):
                    neighbour = (next_row, next_column)
                    if neighbour in left:
                        left.remove(neighbour)
                        region.append(neighbour)
                        queue.append(neighbour)
        regions.append(region)
    return regions


def has_core(region):
    """True if some cell of the region has all 8 of its neighbours in it too.

    That means the region is at least 3 x 3 cells somewhere, so a thin line
    (the edge of a wall that moved a cell between two scans) does not count.
    """
    cells = set(region)
    return any(all((row + dr, column + dc) in cells
                   for dr in (-1, 0, 1) for dc in (-1, 0, 1))
               for row, column in region)


def find_changes(old_grid, new_grid, transform=None):
    """What is different between two saved maps of the same place.

    `transform` (align_scans()) is how the old map sits on the new one: each
    new cell is compared with the old cell under the same spot of the house,
    not the same row and column, so a map that came out slightly turned is
    not a wall "appearing" all along every wall.

    Only cells that both maps have seen are compared. A cell that was free
    and is now solid is "appeared", one that was solid and is now free is
    "disappeared". Regions that are too small or too thin are dropped.

    Args:
        old_grid, new_grid (Path): the earlier and the later grid.npz.

    Returns:
        list[dict] | None: None if the two maps do not line up (see
        maps_line_up()), otherwise the changes, biggest first, at most
        MAX_CHANGES, each with change_type ('appeared' or 'disappeared'),
        x and y (world position of the middle, in metres), and width and
        height (metres, along x and along y).

    Raises:
        ValueError, KeyError, zipfile.BadZipFile, OSError: a layer is missing
        or not what the simulation writes.
    """
    old_values, old_shape = read_array(old_grid, "solid_layer")
    new_values, new_shape = read_array(new_grid, "solid_layer")
    if len(new_shape) != 2 or old_shape != new_shape:
        return None
    resolution = read_floats(new_grid, "resolution")[0]
    origin_x, origin_y = read_floats(new_grid, "origin")[:2]
    old_resolution = read_floats(old_grid, "resolution")[0]
    old_x, old_y = read_floats(old_grid, "origin")[:2]
    if not maps_line_up((old_resolution, old_x, old_y), (resolution, origin_x, origin_y)):
        return None

    columns = new_shape[1]
    before, after = classify_cells(old_values), classify_cells(new_values)
    if transform is not None and transform != (0.0, 0.0, 0.0):
        rows = new_shape[0]
        shifted = [NOT_SEEN] * len(after)
        for index, now in enumerate(after):
            if now == NOT_SEEN:
                continue
            row, column = divmod(index, columns)
            x, y = _unmoved(transform, origin_x + (column + 0.5) * resolution,
                            origin_y + (row + 0.5) * resolution)
            old_column, old_row = int((x - old_x) // old_resolution), int((y - old_y) // old_resolution)
            if 0 <= old_row < rows and 0 <= old_column < columns:
                shifted[index] = before[old_row * columns + old_column]
        before = shifted
    appeared, disappeared = set(), set()
    for index, (was, now) in enumerate(zip(before, after)):
        if was and now and was != now:
            (appeared if now == SOLID else disappeared).add(divmod(index, columns))

    changes = []
    for kind, cells in (("appeared", appeared), ("disappeared", disappeared)):
        for region in clusters(cells):
            if len(region) < MIN_CHANGE_CELLS or not has_core(region):
                continue
            rows = [row for row, _ in region]
            cols = [column for _, column in region]
            changes.append({
                "change_type": kind,
                "cells": len(region),
                "x": origin_x + (sum(cols) / len(cols) + 0.5) * resolution,
                "y": origin_y + (sum(rows) / len(rows) + 0.5) * resolution,
                "width": (max(cols) - min(cols) + 1) * resolution,
                "height": (max(rows) - min(rows) + 1) * resolution,
            })
    changes.sort(key=lambda change: -change["cells"])
    return changes[:MAX_CHANGES]


def describe_change(change):
    """A short sentence for the dashboard, like "Something appeared here, about 0.6 x 0.4 m"."""
    what = "appeared here" if change["change_type"] == "appeared" else "is gone from here"
    return f"Something {what}, about {change['width']:.1f} x {change['height']:.1f} m"


def read_objects(path):
    """A run's objects.json, or None if there is none (or it can't be read).

    Args:
        path (Path): the objects.json file.

    Returns:
        dict | None: {"objects": [...], "views": [[x, y, yaw], ...], "camera": {...}}.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("objects"), list):
        return None
    data.setdefault("views", [])
    data.setdefault("camera", {})
    return data


class SeenMap:
    """One saved map, as NOT_SEEN / FREE / SOLID cells, for checking lines of sight."""

    def __init__(self, grid_path):
        values, shape = read_array(grid_path, "solid_layer")
        if len(shape) != 2:
            raise ValueError("solid_layer is not a grid")
        self.rows, self.columns = shape
        self.cells = classify_cells(values)
        self.resolution = read_floats(grid_path, "resolution")[0]
        self.origin_x, self.origin_y = read_floats(grid_path, "origin")[:2]

    def at(self, x, y):
        """The cell under a point (metres, map frame); NOT_SEEN off the map."""
        column = int((x - self.origin_x) // self.resolution)
        row = int((y - self.origin_y) // self.resolution)
        if 0 <= row < self.rows and 0 <= column < self.columns:
            return self.cells[row * self.columns + column]
        return NOT_SEEN


def could_see(view, x, y, reach, camera, seen_map):
    """True if a viewpoint had the spot (x, y) in view, in range, and unblocked.

    Args:
        view (list): [x, y, yaw] of the lens (yaw anticlockwise from +x).
        x, y (float): the spot, metres, map frame.
        reach (float): the line of sight stops this far short of the spot
            (the object's own half-width): its last stretch is the object.
        camera (dict): {"hfov": degrees, "max_range": metres}.
        seen_map (SeenMap): the map made from the same run as the view.

    Returns:
        bool
    """
    view_x, view_y, yaw = view[:3]
    dx, dy = x - view_x, y - view_y
    distance = math.hypot(dx, dy)
    if distance < LOOK_MIN or distance > float(camera.get("max_range", 5.0)):
        return False
    off_centre = math.atan2(dy, dx) - yaw
    off_centre = math.atan2(math.sin(off_centre), math.cos(off_centre))
    if abs(off_centre) > math.radians(float(camera.get("hfov", 90.0))) / 2.0 * 0.9:
        return False

    stop = distance - reach
    if stop <= 0:
        return True
    steps = max(1, int(stop / (seen_map.resolution / 2.0)))
    free = 0
    for step in range(1, steps + 1):
        along = step * stop / steps / distance
        cell = seen_map.at(view_x + dx * along, view_y + dy * along)
        if cell == SOLID:
            return False
        if cell == FREE:
            free += 1
    return free >= CLEAR_FRACTION * steps


def looked_at(thing, run, seen_map):
    """True if any of a run's viewpoints could see where `thing` is (could_see())."""
    reach = 0.5 * max(thing.get("size", [0.5, 0.5, 0.5])[0], thing.get("size", [0.5, 0.5, 0.5])[2]) + 0.2
    return any(could_see(view, thing["x"], thing["y"], reach, run.get("camera", {}), seen_map)
               for view in run.get("views", []))


def _fit(pairs):
    """The turn and shift that best put the first points of `pairs` on the second.

    Least squares (2-D Kabsch): pairs is [((x, y), (x', y')), ...].
    Returns (angle, tx, ty).
    """
    n = len(pairs)
    ax = sum(a[0] for a, _ in pairs) / n
    ay = sum(a[1] for a, _ in pairs) / n
    bx = sum(b[0] for _, b in pairs) / n
    by = sum(b[1] for _, b in pairs) / n
    cross = sum((a[0] - ax) * (b[1] - by) - (a[1] - ay) * (b[0] - bx) for a, b in pairs)
    dot = sum((a[0] - ax) * (b[0] - bx) + (a[1] - ay) * (b[1] - by) for a, b in pairs)
    angle = math.atan2(cross, dot) if n > 1 else 0.0
    c, s = math.cos(angle), math.sin(angle)
    return angle, bx - (c * ax - s * ay), by - (s * ax + c * ay)


def _moved(transform, x, y):
    angle, tx, ty = transform
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y + tx, s * x + c * y + ty


def _unmoved(transform, x, y):
    angle, tx, ty = transform
    c, s = math.cos(angle), math.sin(angle)
    x, y = x - tx, y - ty
    return c * x + s * y, -s * x + c * y


def align_scans(old_objects, new_objects):
    """How the old scan's map sits on the new one's, from the objects both have.

    Two scans never put the house in exactly the same place: RTAB-Map's map of
    it comes out a little turned and shifted each time, so every object looks
    a little moved. Most of the furniture has not moved, though, so the turn
    and shift that put the most objects back on themselves is that error.
    Found by trying the turn and shift each two same-class pairs imply (and
    each single pair's shift alone), keeping the one most objects agree with
    to within ALIGN_INLIER -- RANSAC, so the few that really moved cannot
    drag it -- then fitted on the ones that agree.

    Returns:
        tuple: (angle, tx, ty) taking old map points onto the new map, and
        how many objects agreed. (0, 0, 0) if fewer than ALIGN_MIN_OBJECTS
        agree, or the answer is more than drift (ALIGN_MAX_TURN, _SHIFT).
    """
    candidates = [((o["x"], o["y"]), (n["x"], n["y"]), i, j)
                  for i, o in enumerate(old_objects) for j, n in enumerate(new_objects)
                  if o["label"] == n["label"] and math.hypot(o["x"] - n["x"], o["y"] - n["y"]) <= ALIGN_MAX_SHIFT + 1.0]
    if not candidates:
        return (0.0, 0.0, 0.0), 0

    def agreeing(transform):
        close = sorted((math.dist(_moved(transform, *a), b), i, j, a, b) for a, b, i, j in candidates)
        used_i, used_j, kept = set(), set(), []
        for distance, i, j, a, b in close:
            if distance > ALIGN_INLIER:
                break
            if i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
                kept.append((a, b))
        return kept

    hypotheses = [(0.0, b[0] - a[0], b[1] - a[1]) for a, b, _, _ in candidates]
    for k, (a1, b1, i1, j1) in enumerate(candidates):
        for a2, b2, i2, j2 in candidates[k + 1:]:
            if i1 == i2 or j1 == j2:
                continue
            spread = math.dist(a1, a2)
            if spread < 1.0 or abs(spread - math.dist(b1, b2)) > 2 * ALIGN_INLIER:
                continue
            hypotheses.append(_fit([(a1, b1), (a2, b2)]))
            if len(hypotheses) > 6000:
                break

    best, best_kept = (0.0, 0.0, 0.0), agreeing((0.0, 0.0, 0.0))
    for transform in hypotheses:
        if abs(math.degrees(transform[0])) > ALIGN_MAX_TURN or math.hypot(transform[1], transform[2]) > ALIGN_MAX_SHIFT:
            continue
        kept = agreeing(transform)
        if len(kept) > len(best_kept):
            best, best_kept = transform, kept

    if len(best_kept) < ALIGN_MIN_OBJECTS:
        return (0.0, 0.0, 0.0), len(best_kept)
    fitted = _fit(best_kept)
    if abs(math.degrees(fitted[0])) > ALIGN_MAX_TURN or math.hypot(fitted[1], fitted[2]) > ALIGN_MAX_SHIFT:
        return (0.0, 0.0, 0.0), len(best_kept)
    return fitted, len(best_kept)


def compare_objects(old_run, new_run, old_map, new_map):
    """What moved, appeared and disappeared between two runs' objects.

    1. The two scans are lined up on the objects they share (align_scans()),
       so the small turn and shift between their maps is not taken for
       every object moving.
    2. Objects are paired by label, closest pairs first (so two chairs that
       both stayed put are not taken for two that swapped).
    3. What is left of a pair's distance can still be drift: RTAB-Map's error
       is not the same everywhere, but it is about the same for things near
       each other. So the median shift of the pair's neighbours (within
       LOCAL_RADIUS, the ones that did not move) is taken off too.
    4. It is a move only if what is left is more than SAME_PLACE (plus a
       quarter of the object's size) AND more than MOVE_SIGMAS times how
       unsure the two scans are of where it is (objects.py's uncertainty).
       Seen from another side, with the drone's position a little off, the
       same chair lands a little elsewhere; that is not a move.

    What is left over is gone or new -- each only if the run that should have
    seen it really looked there (looked_at()).

    Args:
        old_run, new_run (dict): the two objects.json files (read_objects()).
        old_map, new_map (SeenMap): each run's own map.

    Returns:
        tuple[list[dict], dict]: the changes -- change_type ('moved',
        'appeared' or 'disappeared'), label, x, y, z (where it is now; where
        it was, for 'disappeared'), old_index and new_index (positions in the
        two "objects" lists, None where there is none), and for 'moved' the
        old position and the distance -- and counts of what did not count as
        a change: unchanged, not_rechecked (gone from a spot not looked at
        this time) and first_look (new in a spot not looked at last time).
    """
    old_objects, new_objects = old_run["objects"], new_run["objects"]
    transform, agreed = align_scans(old_objects, new_objects)
    # The old objects where they are on the new scan's map
    placed = [_moved(transform, o["x"], o["y"]) for o in old_objects]

    pairs = sorted(
        (math.hypot(placed[i][0] - new["x"], placed[i][1] - new["y"]), i, j)
        for i, old in enumerate(old_objects)
        for j, new in enumerate(new_objects)
        if old["label"] == new["label"]
    )
    used_old, used_new = set(), set()
    matched = []
    changes = []
    counts = {"unchanged": 0, "not_rechecked": 0, "first_look": 0, "lined_up_on": agreed}

    for distance, i, j in pairs:
        if distance > MOVE_LIMIT or i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        matched.append((i, j))

    def unsure(thing):
        return float(thing.get("uncertainty", 0.1))

    def threshold(i, j):
        size = max(new_objects[j].get("size", [0.5, 0.5, 0.5])[0], new_objects[j].get("size", [0.5, 0.5, 0.5])[2])
        return max(SAME_PLACE + 0.25 * size,
                   MOVE_SIGMAS * math.hypot(unsure(old_objects[i]), unsure(new_objects[j])))

    shifts = {(i, j): (new_objects[j]["x"] - placed[i][0], new_objects[j]["y"] - placed[i][1])
              for i, j in matched}
    still = [(i, j) for i, j in matched if math.hypot(*shifts[(i, j)]) <= threshold(i, j)]

    for i, j in matched:
        dx, dy = shifts[(i, j)]
        # Take off the drift its unmoved neighbours share
        near = [shifts[k] for k in still if k != (i, j)
                and math.hypot(placed[k[0]][0] - placed[i][0], placed[k[0]][1] - placed[i][1]) <= LOCAL_RADIUS]
        if len(near) >= 2:
            dx -= sorted(v[0] for v in near)[len(near) // 2]
            dy -= sorted(v[1] for v in near)[len(near) // 2]
        distance = math.hypot(dx, dy)
        if distance <= threshold(i, j):
            counts["unchanged"] += 1
            continue
        new = new_objects[j]
        changes.append({"change_type": "moved", "label": new["label"],
                        "x": new["x"], "y": new["y"], "z": new.get("z", 0.0),
                        "from_x": placed[i][0], "from_y": placed[i][1], "distance": distance,
                        "old_index": i, "new_index": j})

    for i, old in enumerate(old_objects):
        if i in used_old:
            continue
        # Judged on the new scan's map, where it would be on that map
        there = dict(old, x=placed[i][0], y=placed[i][1])
        if looked_at(there, new_run, new_map):
            changes.append({"change_type": "disappeared", "label": old["label"],
                            "x": there["x"], "y": there["y"], "z": old.get("z", 0.0),
                            "old_index": i, "new_index": None})
        else:
            counts["not_rechecked"] += 1

    for j, new in enumerate(new_objects):
        if j in used_new:
            continue
        # Judged on the old scan's map, where it would be on that map
        ox, oy = _unmoved(transform, new["x"], new["y"])
        if looked_at(dict(new, x=ox, y=oy), old_run, old_map):
            changes.append({"change_type": "appeared", "label": new["label"],
                            "x": new["x"], "y": new["y"], "z": new.get("z", 0.0),
                            "old_index": None, "new_index": j})
        else:
            counts["first_look"] += 1

    return changes, counts


def describe_object_change(change):
    """A short sentence for the dashboard's Details column."""
    if change["change_type"] == "moved":
        return (f"Moved {change['distance']:.1f} m since the last scan "
                f"(was at {change['from_x']:.1f}, {change['from_y']:.1f})")
    if change["change_type"] == "appeared":
        return "New since the last scan"
    return "Gone from where it was in the last scan"


def add_objects(conn, session_id, run, started_at, ended_at):
    """Saves a run's trusted objects as ObjectRecord rows.

    Returns:
        list[int]: the new object_ids, in the order of run["objects"].
    """
    ids = []
    for thing in run["objects"]:
        ids.append(conn.execute(
            "INSERT INTO ObjectRecord (session_id, label, x, y, z, confidence, "
            "first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, str(thing["label"]), float(thing["x"]), float(thing["y"]),
             float(thing.get("z", 0.0)), round(min(1.0, int(thing.get("sightings", 1)) / 10.0), 2),
             started_at, ended_at),
        ).lastrowid)
    return ids


def saved_object_ids(conn, session_id, run):
    """The ObjectRecord ids of an earlier scan, in the order of its objects.json.

    They were saved in that order (add_objects()); each is checked against the
    label and position, and None is given for any that does not match.
    """
    rows = conn.execute(
        "SELECT object_id, label, x, y FROM ObjectRecord WHERE session_id = ? ORDER BY object_id",
        (session_id,),
    ).fetchall()
    ids = []
    for index, thing in enumerate(run["objects"]):
        row = rows[index] if index < len(rows) else None
        same = (row is not None and row["label"] == thing["label"]
                and abs(row["x"] - thing["x"]) < 1e-3 and abs(row["y"] - thing["y"]) < 1e-3)
        ids.append(row["object_id"] if same else None)
    return ids


def add_object_changes(conn, previous_id, session_id, changes, new_ids, old_ids):
    """Saves compare_objects() changes as ChangeRecord rows tied to their objects.

    A moved or new object is tied to this scan's ObjectRecord; a gone one to
    the earlier scan's (it is not in this one).
    """
    for change in changes:
        if change["new_index"] is not None:
            object_id = new_ids[change["new_index"]]
        else:
            object_id = old_ids[change["old_index"]] if change["old_index"] < len(old_ids) else None
        conn.execute(
            "INSERT INTO ChangeRecord (object_id, previous_session_id, current_session_id, "
            "change_type, x, y, z, description, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (object_id, previous_id, session_id, change["change_type"], change["x"], change["y"],
             change["z"], describe_object_change(change), db.now()),
        )


def near_an_object_change(change, object_changes):
    """True if a map change sits where an object change already explains it."""
    for other in object_changes:
        spots = [(other["x"], other["y"])]
        if other["change_type"] == "moved":
            spots.append((other["from_x"], other["from_y"]))
        if any(math.hypot(change["x"] - x, change["y"] - y) <= NEAR_AN_OBJECT for x, y in spots):
            return True
    return False


def grids_line_up(old_grid, new_grid):
    """True if two saved maps share a frame (maps_line_up() on their own numbers)."""
    return maps_line_up(
        (read_floats(old_grid, "resolution")[0], *read_floats(old_grid, "origin")[:2]),
        (read_floats(new_grid, "resolution")[0], *read_floats(new_grid, "origin")[:2]),
    )


def previous_saved_scan(conn, user_id, session_id, saved_dir, with_objects=False):
    """The user's latest earlier scan that has a saved map file.

    Args:
        conn: an open database connection.
        user_id (int): whose scans to look at (only their own drones').
        session_id (int): the new scan; only earlier ones count.
        saved_dir (Path): where saved maps are.
        with_objects (bool): only scans that also saved their objects. A scan
            of objects is compared with the last scan of objects, not with a
            map someone drove round by hand in between.

    Returns:
        tuple[int, Path] | None: that scan's session_id and its grid.npz, or
        None if this is the first one (the baseline).
    """
    rows = conn.execute(
        "SELECT s.session_id FROM Session s JOIN Drone d ON d.drone_id = s.drone_id "
        "WHERE d.owner_id = ? AND s.session_id < ? ORDER BY s.session_id DESC",
        (user_id, session_id),
    ).fetchall()
    for row in rows:
        path = saved_dir / f"session-{row['session_id']}" / MAP_FILE
        if path.is_file() and (not with_objects or (path.parent / OBJECTS_FILE).is_file()):
            return row["session_id"], path
    return None


def keep_memory(folder, memory_dir, destination):
    """Copies the brain's memory folder into the scan's saved folder.

    It keeps its place under memory/ (<scene>/<pose source>), because that is
    where the brain looks for it when it is put back.

    Returns:
        Path: the copy.
    """
    relative = Path(folder).relative_to(memory_dir)
    copy = destination / MEMORY_FOLDER / relative
    copy.mkdir(parents=True, exist_ok=True)
    for path in Path(folder).iterdir():
        if path.is_file() and not path.name.endswith(NOT_KEPT):
            shutil.copy2(path, copy / path.name)
    return copy


def restore_last_scan(user_id, memory_dir, conn=None, saved_dir=None):
    """Puts the user's last scan with objects back as a run's memory, to start from.

    The run's memory folder is emptied first: what was there was someone
    else's run, or this user's last one, already saved.

    Args:
        user_id (int): whose scan.
        memory_dir (Path): the run's memory folder (outputs/runs/web-<slot>/memory).

    Returns:
        int | None: the scan's session_id, or None if there is no scan with a
        kept memory to start from (the run then starts fresh).
    """
    saved_dir = Path(saved_dir) if saved_dir else saved_runs_dir()
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        earlier = previous_saved_scan(conn, user_id, 1 << 62, saved_dir, with_objects=True)
    finally:
        if own_conn:
            conn.close()
    if earlier is None:
        return None

    kept = earlier[1].parent / MEMORY_FOLDER
    if not kept.is_dir() or not any(kept.rglob("meta.json")):
        return None

    memory_dir = Path(memory_dir)
    shutil.rmtree(memory_dir, ignore_errors=True)
    shutil.copytree(kept, memory_dir)
    return earlier[0]


def has_object_scan(user_id, conn=None, saved_dir=None):
    """True if the user has a saved scan with objects: the next one is compared with it.

    The website's self-driving scan uses this to decide what to run: the
    house as it is for the first scan (the baseline), and with furniture
    moved after that.
    """
    saved_dir = Path(saved_dir) if saved_dir else saved_runs_dir()
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        return previous_saved_scan(conn, user_id, 1 << 62, saved_dir, with_objects=True) is not None
    finally:
        if own_conn:
            conn.close()


def add_changes(conn, previous_id, session_id, changes):
    """Saves changes found by find_changes() as ChangeRecord rows (not tied to an object)."""
    for change in changes:
        conn.execute(
            "INSERT INTO ChangeRecord (object_id, previous_session_id, current_session_id, "
            "change_type, x, y, z, description, detected_at) "
            "VALUES (NULL, ?, ?, ?, ?, ?, NULL, ?, ?)",
            (previous_id, session_id, change["change_type"], change["x"], change["y"],
             describe_change(change), db.now()),
        )


def find_or_make_drone(conn, user_id):
    """The drone a run is saved under: the user's own, or a new simulated one.

    Args:
        conn: an open database connection.
        user_id (int): who the run belongs to.

    Returns:
        int: a drone_id. An active drone is preferred. A user with no drone
        at all gets a new active one called DELTA-SIM-U<user id>.
    """
    row = conn.execute(
        "SELECT drone_id FROM Drone WHERE owner_id = ? "
        "ORDER BY (status = 'active') DESC, drone_id LIMIT 1",
        (user_id,),
    ).fetchone()
    if row:
        return row["drone_id"]
    return conn.execute(
        "INSERT INTO Drone (serial_number, owner_id, status) VALUES (?, ?, 'active')",
        (f"DELTA-SIM-U{user_id:04d}", user_id),
    ).lastrowid


def import_run(user_id, memory_dir, started_at, ended_at, conn=None, saved_dir=None):
    """Saves one finished run's map as a new scan for a user.

    Args:
        user_id (int): the user who ran it.
        memory_dir (str | Path): the run's memory folder (the map itself is
            found inside it, see find_map_folder()).
        started_at (str): when the run started, "YYYY-MM-DD HH:MM:SS" UTC.
        ended_at (str): when it ended, same format.
        conn: an open connection to use (the tests pass one); default opens the
            database from db.connect() and closes it afterwards.
        saved_dir (Path): where to copy the files; default saved_runs_dir().

    Returns:
        int | None: the new session_id (its changes since the user's previous
        saved scan are saved too, see find_changes()), or None if there was nothing to save
        (no map in the folder, or a map older than this run: that folder is
        reused, so an old file there belongs to somebody else's run).

    Raises:
        sqlite3.Error: the database refused a row (nothing is saved then).
        OSError: a file could not be copied (nothing is saved then).
    """
    folder = find_map_folder(memory_dir)
    if folder is None:
        return None
    grid = folder / MAP_FILE

    started = datetime.strptime(started_at, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    if grid.stat().st_mtime < started.timestamp() - CLOCK_SLACK:
        return None

    resolution = read_floats(grid, "resolution")[0]
    origin_x, origin_y = read_floats(grid, "origin")[:2]

    saved_dir = Path(saved_dir) if saved_dir else saved_runs_dir()
    own_connection = conn is None
    conn = conn or db.connect()
    destination = None

    try:
        with conn:  # one transaction: all of it or none of it
            drone_id = find_or_make_drone(conn, user_id)
            session_id = conn.execute(
                "INSERT INTO Session (drone_id, started_at, ended_at) VALUES (?, ?, ?)",
                (drone_id, started_at, ended_at),
            ).lastrowid

            destination = saved_dir / f"session-{session_id}"
            destination.mkdir(parents=True, exist_ok=True)

            def add_file(name, mime_type):
                return conn.execute(
                    "INSERT INTO File (session_id, drone_id, owner_id, file_type, filename, "
                    "storage_url, mime_type, size_bytes, captured_at, uploaded_at) "
                    "VALUES (?, ?, ?, 'map_export', ?, ?, ?, ?, ?, ?)",
                    (session_id, drone_id, user_id, name,
                     f"{saved_dir.name}/session-{session_id}/{name}", mime_type,
                     (destination / name).stat().st_size, ended_at, db.now()),
                ).lastrowid

            map_file_id = None
            for name in (MAP_FILE, REPLICA_FILE, OBJECTS_FILE):
                source = folder / name
                if not source.is_file():
                    continue
                shutil.copy2(source, destination / name)
                file_id = add_file(name, "application/json" if name == OBJECTS_FILE
                                   else "application/octet-stream")
                if name == MAP_FILE:
                    map_file_id = file_id

            # The brain's whole memory, for the next self-driving run to start from
            if (folder / OBJECTS_FILE).is_file():
                keep_memory(folder, Path(memory_dir), destination)

            try:
                picture = draw_map(grid)
            except Exception:
                picture = None      # a map is worth saving even if it can't be drawn
            if picture:
                (destination / PICTURE_FILE).write_bytes(picture)
                add_file(PICTURE_FILE, "image/png")
                try:
                    (destination / PICTURE_BOUNDS_FILE).write_text(json.dumps(picture_bounds(grid)))
                except Exception:
                    pass        # worked out again when the dashboard asks (saved_picture_bounds())

            conn.execute(
                "INSERT INTO MapRecord (session_id, file_id, resolution, origin_x, origin_y) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, map_file_id, resolution, origin_x, origin_y),
            )

            # The objects it trusted (a run that tracked none has no objects.json)
            new_run = read_objects(folder / OBJECTS_FILE)
            new_ids = add_objects(conn, session_id, new_run, started_at, ended_at) if new_run else []

            # What changed since this user's last saved scan (none for the first one)
            earlier = previous_saved_scan(conn, user_id, session_id, saved_dir,
                                          with_objects=new_run is not None)
            changes = []
            if earlier:
                # How the two maps sit on each other, from the furniture both
                # scans have (none without objects: compared cell for cell)
                old_run = read_objects(earlier[1].parent / OBJECTS_FILE)
                transform = None
                if new_run and old_run:
                    transform, _ = align_scans(old_run["objects"], new_run["objects"])
                try:
                    changes = find_changes(earlier[1], grid, transform) or []
                except Exception:
                    changes = []    # a map is worth saving even if it can't be compared

                # Objects: compared only when both runs tracked them and the maps
                # share a frame. A map change where an object change already
                # explains it is the same change, so it is not listed twice.
                object_changes = []
                if new_run and old_run:
                    try:
                        if grids_line_up(earlier[1], grid):
                            object_changes, _ = compare_objects(
                                old_run, new_run, SeenMap(earlier[1]), SeenMap(grid))
                    except Exception:
                        object_changes = []     # still worth saving without them
                if object_changes:
                    changes = [c for c in changes if not near_an_object_change(c, object_changes)]
                    add_object_changes(conn, earlier[0], session_id, object_changes, new_ids,
                                       saved_object_ids(conn, earlier[0], old_run))
                add_changes(conn, earlier[0], session_id, changes)
        return session_id
    except Exception:
        if destination is not None:
            shutil.rmtree(destination, ignore_errors=True)  # no half-saved copies
        raise
    finally:
        if own_connection:
            conn.close()


def compare_saved_scans(conn=None, saved_dir=None, redo=False):
    """Compares every user's saved scans with the scan before them, oldest first.

    For scans that were saved before comparing existed (or after the sizes at
    the top were changed). Each user's first scan is the baseline. A scan that
    already has changes is skipped, unless `redo` is True: then its changes
    from comparing maps are deleted and worked out again. Changes tied to an
    object (the demo data) are never touched.

    Args:
        conn: an open connection to use; default opens db.connect() and closes it.
        saved_dir (Path): where the saved maps are; default saved_runs_dir().
        redo (bool): work out the changes of every scan again.

    Returns:
        tuple[int, int]: how many scans were compared and how many changes were saved.
    """
    saved_dir = Path(saved_dir) if saved_dir else saved_runs_dir()
    own_connection = conn is None
    conn = conn or db.connect()
    compared = added = 0
    try:
        with conn:
            owners = [row[0] for row in conn.execute(
                "SELECT DISTINCT owner_id FROM Drone WHERE owner_id IS NOT NULL ORDER BY owner_id")]
            for owner in owners:
                earlier = None
                for row in conn.execute(
                        "SELECT s.session_id FROM Session s JOIN Drone d ON d.drone_id = s.drone_id "
                        "WHERE d.owner_id = ? ORDER BY s.session_id", (owner,)).fetchall():
                    grid = saved_dir / f"session-{row['session_id']}" / MAP_FILE
                    if not grid.is_file():
                        continue
                    if earlier is not None:
                        done = conn.execute(
                            "SELECT 1 FROM ChangeRecord WHERE current_session_id = ? "
                            "AND object_id IS NULL", (row["session_id"],)).fetchone()
                        if redo:
                            conn.execute("DELETE FROM ChangeRecord WHERE current_session_id = ? "
                                         "AND object_id IS NULL", (row["session_id"],))
                        if redo or not done:
                            try:
                                changes = find_changes(earlier[1], grid) or []
                            except Exception:
                                changes = []
                            add_changes(conn, earlier[0], row["session_id"], changes)
                            compared += 1
                            added += len(changes)
                    earlier = (row["session_id"], grid)
        return compared, added
    finally:
        if own_connection:
            conn.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"] and set(sys.argv[2:]) <= {"--redo"}:
        scans, changes = compare_saved_scans(redo="--redo" in sys.argv)
        print(f"Compared {scans} saved scan(s) with the one before; saved {changes} change(s).")
    else:
        print("Usage: python import_run.py compare [--redo]")
        sys.exit(2)
