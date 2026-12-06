"""Export one saved map as the viewer's spatial data layer.

The viewer (simulation/viewer) draws the same house in several forms -- a
floor plan, a vacuum-style room map, grey geometry, the coloured 3D
replica. Those are not separate maps: they are readings of ONE set of
spatial data, which is what this script writes out.

    simulation/viewer/data/<name>/
        map.json        everything small: rooms, doors, walls, the path,
                        dimensions, what layers are present
        rolling.u8      what the ball can roll over (0 unknown, 1 free, 2 solid)
        solid.u8        what is THERE, floor to just under the ceiling
        walls.u8        wall-high only (0.9-1.8 m): the floor plan
        rooms.u8        room id per cell, 0 for none
        points.f32      the 3D replica: x, y, z per point
        colours.u8      its colour, r, g, b per point
        flags.u8        bit 0: the point is ceiling

Everything comes from the brain's own files -- outputs/memory/<scene>/rtabmap
(grid.npz, replica.npz, rtabmap.db) -- and nothing comes from the simulator.
The node poses are read from RTAB-Map's `pose` column, the graph's own
answer; `ground_truth_pose` sits in the same table and is never touched.

Run (brain env):

    python tools/export_map.py                      # the newest saved map
    python tools/export_map.py --map outputs/memory/102816036/rtabmap
    python tools/export_map.py --name my_apartment --stride 2
"""

import argparse
import json
import math
import sqlite3
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import layout  # noqa: E402  (tools/layout.py, beside this file)

from delta import frames  # noqa: E402
from delta.brain import config, occupancy  # noqa: E402
from delta.brain import rooms as rooms_module  # noqa: E402

UNKNOWN, FREE, OCCUPIED = 0, 1, 2

# How far, in metres, a simplified outline may move from the cells it came
# from: enough to drop the grid's 5 cm staircase, not enough to move a wall.
# (A fraction of the whole perimeter, as this first was, collapses a big
# room into a few spikes: the longer the outline, the coarser it gets.)
SIMPLIFY = 0.08

# A wall outline shorter than this, in metres, is a speck.
MIN_WALL = 0.4


# ---------------------------------------------------------------------------
# Finding the map
# ---------------------------------------------------------------------------

def newest_map(root):
    """The most recently saved outputs/memory/<scene>/rtabmap."""
    saved = sorted(
        (path for path in root.glob("*/*/grid.npz")),
        key=lambda path: path.stat().st_mtime,
    )

    if not saved:
        raise SystemExit(f"No saved map under {root}. Fly a mission first.")

    return saved[-1].parent


# ---------------------------------------------------------------------------
# The flight path, from the graph
# ---------------------------------------------------------------------------

def node_poses(database):
    """{node id: 4x4} from RTAB-Map's own optimised poses.

    The blob is the 3x4 of a 4x4 transform, row by row, as floats. Nodes
    whose pose was never set are null and left out.
    """
    out = {}

    if not database.exists():
        return out

    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as link:
        for node, blob in link.execute("select id, pose from Node"):
            if blob is None or len(blob) != 48:
                continue

            pose = np.eye(4)
            pose[:3, :4] = np.array(struct.unpack("<12f", blob)).reshape(3, 4)
            out[int(node)] = pose

    return out


def lidar_poses(log):
    """{node id: 4x4} from the lidar brain's own log.

    One line a node, written when the node is laid down and never revised
    in place: a loop closure writes the corrected pose on the line of the
    node it corrects. The pose is planar -- where on the floor and which
    way round -- because height rides on the points themselves, not on the
    node.
    """
    out = {}

    if not log.exists():
        return out

    for line in open(log):
        record = json.loads(line)
        node = record.get("node")

        if node is None or "pose" not in record:
            continue

        x, y, yaw = record["pose"]
        out[int(node)] = frames.from_planar(float(x), float(y), float(yaw))

    return out


def flight_path(grid, poses):
    """Where the drone was when each kept view was taken, in order.

    A scan is remembered against a node of the graph (its anchor) plus the
    small step from that node to the drone (anchor_from_base), so a loop
    closure that moves the node moves the scan with it. World = both.
    """
    if not poses:
        return []

    path = []

    for scan in grid.scans:
        anchor = poses.get(int(scan.anchor))

        if anchor is None:
            continue

        world = anchor @ np.asarray(scan.anchor_from_base, dtype=np.float64)
        x, y, z = world[:3, 3]
        path.append([round(float(x), 3), round(float(y), 3), round(float(z), 3)])

    return path


# ---------------------------------------------------------------------------
# Shapes out of cells
# ---------------------------------------------------------------------------

def outlines(mask, resolution, corner, min_length=0.0):
    """A 0/1 mask as world-space polylines, the grid's staircase smoothed."""
    found, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    out = []

    for contour in found:
        length = cv2.arcLength(contour, True) * resolution

        if length < min_length:
            continue

        simple = cv2.approxPolyDP(contour, SIMPLIFY / resolution, True)
        points = simple.reshape(-1, 2).astype(np.float64)
        world = points * resolution + np.asarray(corner, dtype=np.float64)
        out.append([[round(float(x), 3), round(float(y), 3)] for x, y in world])

    return out


def room_shape(mask, resolution, corner):
    """One room's outline, its area, and the box that fits round it.

    The box is a MINIMUM-AREA rectangle, not an axis-aligned one: a room
    at an angle to the grid would otherwise be reported far larger than it
    is, and its length and width would be the diagonal.
    """
    found, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not found:
        return None

    contour = max(found, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    (w, h), angle = rect[1], rect[2]
    box = cv2.boxPoints(rect)

    polygons = outlines(mask, resolution, corner)
    cells = int(mask.sum())

    length, width = sorted((w * resolution, h * resolution), reverse=True)

    return {
        "polygons": polygons,
        "area": round(cells * resolution ** 2, 2),
        "perimeter": round(cv2.arcLength(contour, True) * resolution, 2),
        "length": round(length, 2),
        "width": round(width, 2),
        "angle": round(float(angle), 1),
        "box": [
            [round(float(x * resolution + corner[0]), 3),
             round(float(y * resolution + corner[1]), 3)]
            for x, y in box
        ],
    }


# ---------------------------------------------------------------------------
# The 3D replica
# ---------------------------------------------------------------------------

def replica(path, poses, stride, max_points):
    """The 3D replica in world coordinates: points, colours, ceiling flags.

    Each kept view holds its points as the drone saw them -- forward, left,
    and height above the floor (replica.make_view) -- so every view has to
    be turned and moved to where the graph says the drone was. The turn is
    flat, around the drone's heading, and the height is left alone: it is
    already measured from the floor, which is what the viewer wants on its
    vertical axis.

    The x and y that come out are the occupancy grid's own world x and y,
    so the 3D points and the 2D maps land on top of each other.
    """
    if not path.exists():
        return None, None, None

    data = np.load(path)
    all_points = np.asarray(data["points"], dtype=np.float32)
    all_colours = np.asarray(data["colours"], dtype=np.uint8)
    all_ceiling = np.asarray(data["ceiling"], dtype=bool)
    anchors = np.asarray(data["anchors"], dtype=np.int64)
    anchor_from_base = np.asarray(data["anchor_from_base"], dtype=np.float64)
    splits = np.cumsum(np.asarray(data["lengths"], dtype=np.int64))[:-1]

    views = zip(
        anchors,
        anchor_from_base,
        np.split(all_points, splits),
        np.split(all_colours, splits),
        np.split(all_ceiling, splits),
    )

    kept_points, kept_colours, kept_ceiling = [], [], []

    for anchor, step, points, colours, ceiling in views:
        node = poses.get(int(anchor))

        if node is None or not len(points):
            continue

        x, y, yaw = frames.planar(node @ step)
        cos, sin = np.cos(yaw), np.sin(yaw)
        forward, left, height = points[:, 0], points[:, 1], points[:, 2]

        kept_points.append(np.stack([
            x + cos * forward - sin * left,
            y + sin * forward + cos * left,
            height,
        ], axis=1).astype(np.float32))
        kept_colours.append(colours)
        kept_ceiling.append(ceiling)

    if not kept_points:
        return None, None, None

    points = np.concatenate(kept_points)
    colours = np.concatenate(kept_colours)
    ceiling = np.concatenate(kept_ceiling)

    if stride > 1:
        points, colours, ceiling = points[::stride], colours[::stride], ceiling[::stride]

    if len(points) > max_points:
        keep = np.linspace(0, len(points) - 1, max_points).astype(np.int64)
        points, colours, ceiling = points[keep], colours[keep], ceiling[keep]

    return points, colours, ceiling.astype(np.uint8)


def ceiling_height(points, flags):
    """How high the ceiling sits, from the points marked as ceiling.

    The median, not the highest: one stray point through a window would
    otherwise raise the whole room.
    """
    if points is None or flags is None or not flags.any():
        return None

    return round(float(np.median(points[flags.astype(bool), 2])), 2)


# ---------------------------------------------------------------------------
# Writing it out
# ---------------------------------------------------------------------------

def main(args):
    settings = config.load()
    root = config.path(settings.memory.directory)
    source = Path(args.map).resolve() if args.map else newest_map(root)

    grid = occupancy.OccupancyGrid(settings.occupancy, (0.0, 0.0))
    grid.load(source / "grid.npz")

    meta = {}
    meta_path = source / "meta.json"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    bounds = grid.known_bounds(margin=0.5)

    if bounds is None:
        raise SystemExit("That map is empty -- nothing was ever seen.")

    r0, r1, c0, c1 = bounds
    corner = grid.to_world([c0, r0])
    resolution = grid.resolution

    rolling = grid.classes()[r0:r1, c0:c1]
    solid = grid.solid_classes()[r0:r1, c0:c1]
    walls = grid.wall_cells()[r0:r1, c0:c1]

    # Fit walls to the loose cells first, and cut the rooms from THOSE.
    # Raw cells are broken, and a floor plan with holes in its walls has the
    # floor running from room to room, so everything comes out as one room.
    ends, direction = layout.fit(walls, resolution, args.min_wall)
    fitted = layout.draw(ends, walls.shape) if ends else walls

    found = rooms_module.segment(rolling, fitted, resolution, settings.rooms)
    labels = found.labels

    # Rooms, with the numbers a person reads off a floor plan.
    rooms = []

    for room in found.rooms:
        shape = room_shape(labels == room.id, resolution, corner)

        if shape is None:
            continue

        rooms.append({
            "id": int(room.id),
            "name": f"Room {room.id}",
            "named_by": "number",
            "centre": [
                round(float(corner[0] + room.point[0] * resolution), 3),
                round(float(corner[1] + room.point[1] * resolution), 3),
            ],
            **shape,
        })

    doors = [
        {
            "rooms": [int(a) for a in door.rooms],
            "xy": [
                round(float(corner[0] + door.point[0] * resolution), 3),
                round(float(corner[1] + door.point[1] * resolution), 3),
            ],
            "width": round(float(door.width), 2),
        }
        for door in found.doors
    ]

    poses = (node_poses(source / "rtabmap.db")
             or lidar_poses(source / "lidar_slam.jsonl"))
    points, colours, flags = replica(
        source / "replica.npz", poses, args.stride, args.max_points
    )
    path = flight_path(grid, poses)

    out = Path(args.out) if args.out else PROJECT_ROOT / "viewer" / "data" / (
        args.name or meta.get("scene", source.parent.name)
    )
    out.mkdir(parents=True, exist_ok=True)

    (out / "rolling.u8").write_bytes(np.ascontiguousarray(rolling, np.uint8).tobytes())
    (out / "solid.u8").write_bytes(np.ascontiguousarray(solid, np.uint8).tobytes())
    (out / "walls.u8").write_bytes(
        np.ascontiguousarray(walls.astype(np.uint8), np.uint8).tobytes()
    )
    (out / "rooms.u8").write_bytes(
        np.ascontiguousarray(np.minimum(labels, 255).astype(np.uint8), np.uint8).tobytes()
    )

    if points is not None:
        (out / "points.f32").write_bytes(np.ascontiguousarray(points, np.float32).tobytes())
        (out / "colours.u8").write_bytes(np.ascontiguousarray(colours, np.uint8).tobytes())
        (out / "flags.u8").write_bytes(np.ascontiguousarray(flags, np.uint8).tobytes())

    free = int((rolling == FREE).sum())
    seen = int((solid != UNKNOWN).sum())

    document = {
        "name": args.name or meta.get("scene", source.parent.name),
        "scene": meta.get("scene"),
        "saved": meta.get("saved"),
        "source": str(source),
        "grid": {
            "rows": int(r1 - r0),
            "cols": int(c1 - c0),
            "resolution": resolution,
            "origin": [round(float(corner[0]), 3), round(float(corner[1]), 3)],
            "codes": {"unknown": UNKNOWN, "free": FREE, "solid": OCCUPIED},
        },
        "walls": {
            "outlines": outlines(walls, resolution, corner, MIN_WALL),
            "segments": layout.to_world(ends, corner, resolution),
            "metres": layout.length(ends, resolution),
            "direction": round(math.degrees(direction), 1),
            "band": list(settings.occupancy.walls.band),
        },
        "rooms": rooms,
        "doors": doors,
        "shrink": round(float(found.shrink), 2),
        "path": path,
        "points": {
            "count": 0 if points is None else int(len(points)),
            "voxel": float(settings.replica.voxel),
            "up": "z",
            "height_from": "floor",
        },
        "ceiling_height": ceiling_height(points, flags),
        "stats": {
            "free_m2": round(free * resolution ** 2, 1),
            "seen_m2": round(seen * resolution ** 2, 1),
            "rooms": len(rooms),
            "doors": len(doors),
            "views": len(grid.scans),
            "path_points": len(path),
        },
        "missing": [],
    }

    if not path:
        document["missing"].append("flight path (the brain saved no node poses)")

    if points is None:
        document["missing"].append("3D replica (no replica.npz)")

    (out / "map.json").write_text(json.dumps(document, indent=1))

    print(f"{source}  ->  {out}")
    print(f"  window     {r1 - r0} x {c1 - c0} cells at {resolution} m")
    sizes = ", ".join("{:.0f} m2".format(room["area"]) for room in rooms)
    print(f"  rooms      {len(rooms)}  ({sizes})")
    print(f"  doors      {len(doors)}")
    print(f"  walls      {len(ends)} fitted segments, {document['walls']['metres']} m, "
          f"main direction {document['walls']['direction']} deg")
    print(f"  3D points  {document['points']['count']:,}")
    print(f"  path       {len(path)} points from {len(grid.scans)} views")
    print(f"  ceiling    {document['ceiling_height']} m")

    for gap in document["missing"]:
        print(f"  MISSING    {gap}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", help="a saved map folder (default: the newest)")
    parser.add_argument("--name", help="what to call it in the viewer")
    parser.add_argument("--out", help="where to write (default: viewer/data/<name>)")
    parser.add_argument("--min-wall", type=float, default=0.5,
                        help="metres: the shortest run of cells that counts as a wall")
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth 3D point")
    parser.add_argument("--max-points", type=int, default=1_200_000)

    main(parser.parse_args())
