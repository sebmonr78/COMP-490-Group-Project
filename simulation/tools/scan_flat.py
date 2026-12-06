"""Every flat map read straight off the drone's scan -- nothing drawn in.

The scan (the Gaussian splat trained on the drone's own pictures, depth and
camera positions) is a cloud of blobs, each with a place, a height and a
colour. Looked at from above, cell by cell (CELL square), it already says
everything the flat maps need:

    photo      the blobs seen from above, highest drawn last
    height     the highest blob in each cell, coloured by its height
    occupancy  occupied: a blob between FLOOR_TOP and DOOR_HEAD (anything the
               drone could fly into); free: seen, nothing there; grey: unseen
    semantic   wall: stands from the floor to above WALL_TOP and is narrow
               (under NARROW thick); tall thing: as tall but wide; object:
               standing but lower; doorway: nothing below DOOR_HEAD but wall
               above it; floor; unseen
    floor plan rooms are the floor cut by walls, doorways and tall things; a
               piece is a room only if they close ENCLOSED (75 %) of its edge

No house plan, no simulated scene, no boxes, no gaps closed: a cell is what
the scan has in it. Placed from the scan alone (own_spot): the dock -- where
the drone was switched on -- is the origin, and the map is turned so the
scan's own walls run along the page. The simulator's record is not read.

    python tools/scan_flat.py --splat ~/delta-speedtest/splat/raw-house2_scan.splat \\
        --drone viewer/data/house852_scan --record ~/delta-speedtest/house852_scan/record \\
        --web web/data/drone2
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_layout import BLOB, floor_level, place_web_splat, unturn, wall_direction  # noqa: E402

CELL = 0.05          # m: one cell
PIXEL = 0.0125       # m: one pixel of the pictures (4 to a cell)
SOLID = 128          # opacity (of 255) for a blob to be a surface
SHOWN = 77           # opacity for a blob to show in the photo (the cell is seen)
FINEST = 0.10        # m: bigger blobs are haze, not surface
FLOOR_TOP = 0.15     # m: blobs below this are floor (the scan's floor is ~10 cm fuzzy)
DOOR_HEAD = 1.9      # m: what the drone could fly into is below this
WALL_TOP = 2.0       # m: a wall reaches above this
NARROW = 0.40        # m: a wall is thinner than this
ENCLOSED = 0.75      # share of its edge walls must close for a room
ROOM_SMALLEST = 1.0  # m2
GAP = 3              # cells: wall cells this close are one line (10 cm gaps)
EDGE = 0.5           # m of paper round the scan
LEGEND = 3.0         # m of paper on the right for the key
VOXEL = 0.04         # m: the grey mesh's grain
BLUR = 1.6           # voxels: each blob spread this much, as the scan itself is soft
LEVEL = 0.35         # share of a single solid blob's peak where the surface is
MESH_TRIANGLES = 600_000
FUSE_VOXEL = 0.02     # m: the fused grey surface's grain
FUSE_RANGE = 4.0     # m: depth further than this is too soft to trust
SMALLEST_PIECE = 300 # triangles: loose floating bits smaller than this go
DOCK = 0.6           # m: the dock pad, a little wider than the 45 cm drone

# Things (scan_objects.py's sightings gathered into objects).
# The ten the map shows, each a group of the detector's words ("any kind",
# as the glasses name things): it calls most tables desks, so both are a
# table here. Every other word it was asked still helps name a room.
SHOW = {"bed": ["bed"], "sofa": ["sofa"], "chair": ["chair", "stool"], "table": ["table", "desk"],
        "television": ["television"], "refrigerator": ["refrigerator"], "toilet": ["toilet"],
        "bath": ["bathtub", "shower"], "sink": ["sink"], "door": ["door"]}
# How far apart (m) two sightings' middles may be and still be the same thing.
REACH = {"chair": 0.35, "toilet": 0.35, "sink": 0.35, "table": 0.6, "television": 0.5, "door": 0.5,
         "refrigerator": 0.5, "sofa": 0.8, "bath": 0.8, "bed": 1.0}
CONFIRM = 5          # pictures a thing needs (the glasses wait for 3 sightings live; a
                     # scan flight looks at everything tens of times, so 5 is still few)
TOUCH = 2            # cells (10 cm): big things of one kind this close -- no air between -- are one
BRIDGE = 12          # cells (60 cm): how far apart two pieces of one big thing may be, solid between
GROW = 2             # cells: how far past its sightings' cubes the scan may fill a thing in
THIN = {"door", "television"}  # upright and flat: from above the scan can't fill them, so cubes only
TOGETHER = [{"chair", "table"}]  # kinds that stand in each other's outlines, both really there
FIT = 1.15          # a thing's box lies along the walls unless that is this much bigger than its tightest
LEAST = {"bed": (1.5, 0.75), "sofa": (0.9, 0.5), "bath": (0.7, 0.5), "refrigerator": (0.4, 0.4),
         "table": (0.3, 0.3)}  # m, long x short: smaller than this, it is not one
BIG = {"bed", "sofa", "table", "bath", "television", "refrigerator"}
THING_CELL = 0.05    # m: a thing's shape, in cubes this big
FIRM_SHARE = 0.2     # a cube is part of a thing when this share of its sightings put points there
SAME_THING = 0.5     # share of the smaller footprint two kinds overlap by to be one thing

# What a thing says about the room it is in (the glasses' rooms.EVIDENCE).
EVIDENCE = {
    "bed": {"bedroom": 4.0}, "wardrobe": {"bedroom": 1.0}, "chest of drawers": {"bedroom": 1.0},
    "toilet": {"bathroom": 3.0}, "bath": {"bathroom": 3.0},
    "sink": {"bathroom": 1.0, "kitchen": 1.0},
    "refrigerator": {"kitchen": 3.0}, "stove": {"kitchen": 3.0}, "microwave": {"kitchen": 2.0},
    "kitchen counter": {"kitchen": 2.0},
    "sofa": {"living room": 3.0}, "television": {"living room": 2.0}, "fireplace": {"living room": 2.0},
    "piano": {"living room": 1.0}, "ottoman": {"living room": 0.5},
    "table": {"dining room": 1.0}, "chair": {"dining room": 0.5},
    "computer monitor": {"office": 2.0}, "printer": {"office": 2.0}, "bookshelf": {"office": 1.0},
    "washing machine": {"laundry room": 3.0}, "laundry basket": {"laundry room": 2.0},
}
ROOM_REACH = 0.5     # m: a thing on a wall line counts for the room this near it
NAMED_FROM = 2.0    # least evidence that names a room (the glasses' NAMED_FROM)
HALLWAY_WIDTH = 1.6  # m: a room with nothing to name it, this narrow ...
HALLWAY_LENGTH = 3.0  # ... and at least this many widths long, is a hallway
DOCK_GREEN = (40, 170, 100)

PAPER = (247, 246, 243)
UNSEEN = (205, 205, 205)
INK = (40, 40, 40)
SEMANTIC = {         # RGB
    "wall": (60, 60, 70),
    "tall thing": (150, 90, 160),
    "object": (225, 150, 60),
    "doorway": (90, 170, 220),
    "floor": (235, 232, 222),
    "unseen": UNSEEN,
}
CELL_KINDS = ["unseen", "floor", "object", "tall thing", "wall", "doorway"]  # cells.npz codes
ROOM_TINTS = [(244, 214, 200), (207, 226, 243), (214, 236, 208), (243, 230, 190),
              (226, 212, 240), (200, 232, 228), (240, 208, 222), (222, 222, 200)]


def footprints(blobs):
    """Each blob's footprint from above: the ellipse its 3D spread makes on
    the floor, 1.5 sigma across (long, short, in metres; turned, degrees)."""
    q = (blobs["r"].astype(np.float64) - 128) / 128
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    w, x, y, z = q.T
    turn = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
    spread = turn * blobs["s"].astype(np.float64)[:, None, :] ** 2 @ turn.transpose(0, 2, 1)
    a, b, c = spread[:, 0, 0], spread[:, 0, 1], spread[:, 1, 1]
    mid, half = (a + c) / 2, np.sqrt(((a - c) / 2) ** 2 + b * b)
    long = 1.5 * np.sqrt(mid + half)
    short = 1.5 * np.sqrt(np.maximum(mid - half, 0))
    deg = np.degrees(0.5 * np.arctan2(2 * b, a - c))

    return long, short, deg


class Sheet:
    """Cells over the scan, with paper on the right for the key."""

    def __init__(self, low, high):
        self.low = np.array(low, float)
        self.high = np.array(high, float)
        self.rows = int(math.ceil((high[1] - low[1]) / CELL))
        self.cols = int(math.ceil((high[0] - low[0] + LEGEND) / CELL))
        self.scale = int(round(CELL / PIXEL))

    def cells(self, xy):
        col = np.floor((xy[:, 0] - self.low[0]) / CELL).astype(np.int64)
        row = np.floor((xy[:, 1] - self.low[1]) / CELL).astype(np.int64)
        good = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)

        return row[good], col[good], good

    def count(self, xy):
        out = np.zeros((self.rows, self.cols), np.int32)
        row, col, _ = self.cells(xy)
        np.add.at(out, (row, col), 1)

        return out

    def top(self, xyz):
        out = np.full((self.rows, self.cols), -1.0, np.float32)
        row, col, good = self.cells(xyz)
        np.maximum.at(out, (row, col), xyz[good, 2].astype(np.float32))

        return out

    def cover(self, xyz, flat):
        """Each blob drawn over the cells its footprint from above covers
        (its ellipse at 1.5 sigma), lowest first, so each cell keeps the
        height of the highest blob on it; -1 where no blob reaches."""
        out = np.full((self.rows, self.cols), -1.0, np.float32)
        order = np.argsort(xyz[:, 2])
        col = (xyz[order, 0] - self.low[0]) / CELL - 0.5
        row = (xyz[order, 1] - self.low[1]) / CELL - 0.5
        long, short, deg = (v[order] for v in flat)

        for c, r, z, a, b, d in zip(col, row, xyz[order, 2], long / CELL, short / CELL, deg):
            if a < 0.5:
                out[int(round(r)) % self.rows, int(round(c)) % self.cols] = z
            else:
                cv2.ellipse(out, (int(round(c)), int(round(r))), (int(round(a)), int(round(b))),
                            float(d), 0, 360, float(z), -1)

        return out

    def picture(self, rgb_cells):
        """Cells to a picture, +y of the house up the picture."""
        big = np.repeat(np.repeat(rgb_cells, self.scale, 0), self.scale, 1)

        return np.ascontiguousarray(big[::-1])

    def pixel(self, xy):
        """Where a point in metres lands on the picture."""
        x = (xy[0] - self.low[0]) / PIXEL
        y = self.rows * self.scale - (xy[1] - self.low[1]) / PIXEL

        return int(round(x)), int(round(y))

    def key_x(self):
        return int(round((self.high[0] - self.low[0] + 0.3) / PIXEL))


def write(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR))


def text(picture, words, at, size=0.5, colour=INK, thick=1):
    cv2.putText(picture, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def key(picture, sheet, entries, title):
    """Coloured squares and their words, in the paper on the right."""
    x, y = sheet.key_x(), 40
    text(picture, title, (x, y), 0.55, thick=2)

    for words, colour in entries:
        y += 32
        cv2.rectangle(picture, (x, y - 16), (x + 22, y + 4), colour, -1)
        cv2.rectangle(picture, (x, y - 16), (x + 22, y + 4), INK, 1)
        text(picture, words, (x + 32, y))


def with_dock(picture, sheet, dock):
    """The dock -- where the drone was switched on -- as a green pad, and its
    line in the key."""
    centre, (fx, fy) = np.array(dock["xy"]), dock["facing"]
    ahead, side = np.array([fx, fy]), np.array([-fy, fx])
    half = DOCK / 2
    corners = [centre + half * (a * ahead + b * side) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    pad = np.array([sheet.pixel(c) for c in corners], np.int32)
    cv2.fillPoly(picture, [pad], DOCK_GREEN)
    cv2.polylines(picture, [pad], True, (15, 90, 50), 3, cv2.LINE_AA)

    x, y = sheet.key_x(), 760
    cv2.rectangle(picture, (x, y - 16), (x + 22, y + 4), DOCK_GREEN, -1)
    cv2.rectangle(picture, (x, y - 16), (x + 22, y + 4), INK, 1)
    text(picture, "dock: where it started", (x + 32, y))

    return picture


def grey_mesh(xyz, weight, low, high, top, out):
    """One surface through the scan's solid blobs, in one colour: the blobs'
    opacity summed in VOXEL cells, softened by BLUR, and the surface where it
    crosses LEVEL (marching cubes). Small loose pieces are dropped; nothing
    is added."""
    import open3d as o3d
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    lo = np.array([low[0], low[1], -0.1])
    shape = np.ceil((np.array([high[0], high[1], top]) - lo) / VOXEL).astype(int) + 1
    at = np.floor((xyz - lo) / VOXEL).astype(int)
    keep = np.all((at >= 0) & (at < shape), axis=1)
    volume = np.zeros(shape, np.float32)
    np.add.at(volume, tuple(at[keep].T), weight[keep])
    volume = gaussian_filter(volume, BLUR)
    peak = 1.0 / ((2 * np.pi) ** 1.5 * BLUR ** 3)          # one full blob, spread
    verts, faces, _, _ = marching_cubes(volume, LEVEL * peak)
    verts = verts * VOXEL + lo

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
    which, sizes, _ = mesh.cluster_connected_triangles()
    which, sizes = np.asarray(which), np.asarray(sizes)
    mesh.remove_triangles_by_mask(sizes[which] < SMALLEST_PIECE)
    mesh.remove_unreferenced_vertices()
    made = len(mesh.triangles)

    if made > MESH_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(MESH_TRIANGLES)

    corners = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].reshape(-1, 3).astype(np.float32)

    with open(out, "wb") as handle:
        handle.write(corners.tobytes())
        handle.write(np.full(corners.shape, 200, np.uint8).tobytes())

    print(f"  grey mesh  {made:,} triangles through the scan's blobs "
          f"({(sizes < SMALLEST_PIECE).sum():,} loose bits dropped) -> {len(corners) // 3:,} kept")

    return len(corners)


def fused_mesh(depths_file, place, out):
    """One surface from the scan's own depth pictures (splat_depths.py: the
    scan rendered from where the drone's camera stood), fused the usual way
    (a truncated signed distance volume, FUSE_VOXEL fine). Placed like
    everything else; small loose pieces dropped; one colour."""
    import open3d as o3d

    got = np.load(depths_file)
    width, height = int(got["width"]), int(got["height"])
    K = got["K"]
    lens = o3d.camera.PinholeCameraIntrinsic(width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=FUSE_VOXEL, sdf_trunc=FUSE_VOXEL * 3,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
    grey = o3d.geometry.Image(np.full((height, width, 3), 128, np.uint8))

    for depth, c2w in zip(got["depth"], got["c2w"]):
        depth = depth.astype(np.float32)
        depth[depth < 0.15] = 0
        picture = o3d.geometry.RGBDImage.create_from_color_and_depth(
            grey, o3d.geometry.Image(depth), depth_scale=1.0, depth_trunc=FUSE_RANGE,
            convert_rgb_to_intensity=False)
        volume.integrate(picture, lens, np.linalg.inv(c2w.astype(np.float64)))

    mesh = volume.extract_triangle_mesh()
    which, sizes, _ = mesh.cluster_connected_triangles()
    which, sizes = np.asarray(which), np.asarray(sizes)
    mesh.remove_triangles_by_mask(sizes[which] < SMALLEST_PIECE)
    mesh.remove_unreferenced_vertices()
    made = len(mesh.triangles)

    if made > MESH_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(MESH_TRIANGLES)

    corners = place(np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].reshape(-1, 3)).astype(np.float32)

    with open(out, "wb") as handle:
        handle.write(corners.tobytes())
        handle.write(np.full(corners.shape, 200, np.uint8).tobytes())

    print(f"  grey mesh  fused from {len(got['depth'])} depth pictures of the scan: {made:,} triangles "
          f"({(sizes < SMALLEST_PIECE).sum():,} loose bits dropped) -> {len(corners) // 3:,} kept")

    return len(corners)


# ---------------------------------------------------------------------------

def photo(sheet, xyz, rgb, flat, alpha, scales, cut):
    """The blobs from above, each its own footprint: lowest first, so the
    highest is what shows."""
    picture = np.zeros((sheet.rows * sheet.scale, sheet.cols * sheet.scale, 3), np.uint8)
    picture[:] = PAPER
    keep = (alpha >= SHOWN) & (scales.max(1) <= 0.15) & (xyz[:, 2] < cut)
    order = np.flatnonzero(keep)[np.argsort(xyz[keep, 2])]
    long, short, deg = flat

    for i in order:
        px, py = sheet.pixel(xyz[i])
        a, b = max(int(round(long[i] / PIXEL)), 1), max(int(round(short[i] / PIXEL)), 1)
        cv2.ellipse(picture, (px, py), (a, b), -float(deg[i]), 0, 360,
                    tuple(int(v) for v in rgb[i]), -1)

    key(picture, sheet, [], "the scan from above")

    return picture


def height_map(sheet, top, cut):
    shade = np.clip(top / cut, 0, 1)
    turbo = cv2.applyColorMap((shade * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    cells = np.where((top >= -0.5)[..., None], turbo, np.array(UNSEEN, np.uint8))
    cells[:, int(round((sheet.high[0] - sheet.low[0]) / CELL)):] = PAPER
    picture = sheet.picture(cells)

    # The key: the colour bar, metres beside it.
    x, y0, y1 = sheet.key_x(), 80, 80 + 520
    text(picture, "highest point of the scan", (x, 40), 0.55, thick=2)
    text(picture, "in each 5 cm cell", (x, 62), 0.5)

    for y in range(y0, y1):
        level = 1 - (y - y0) / (y1 - y0)
        c = cv2.applyColorMap(np.array([[int(level * 255)]], np.uint8), cv2.COLORMAP_TURBO)[0, 0, ::-1]
        cv2.line(picture, (x, y), (x + 30, y), tuple(int(v) for v in c), 1)

    for metres in np.arange(0, cut + 1e-6, 0.5):
        y = int(y1 - metres / cut * (y1 - y0))
        cv2.line(picture, (x + 30, y), (x + 38, y), INK, 1)
        text(picture, f"{metres:.1f} m", (x + 44, y + 5))

    cv2.rectangle(picture, (x, y1 + 30), (x + 30, y1 + 50), UNSEEN, -1)
    text(picture, "not seen", (x + 44, y1 + 46))

    return picture


def outside_of(kinds):
    """Unseen cells joined to the sheet's edge: beyond the scanned house."""
    unseen = (kinds == "unseen").astype(np.uint8)
    count, labels = cv2.connectedComponents(unseen, connectivity=4)
    edge = set(np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])) - {0}

    return np.isin(labels, list(edge))


def rooms_of(sheet, kinds):
    """The floor cut by walls, doorways and tall things; each piece's edge
    closed ENCLOSED by them is a room."""
    # Wall cells a cell or two apart are one wall line (the scan is dotted).
    barrier = np.isin(kinds, ["wall", "doorway", "tall thing"])
    barrier = cv2.dilate(barrier.astype(np.uint8), np.ones((GAP, GAP), np.uint8)).astype(bool)
    ground = np.isin(kinds, ["floor", "object", "unseen"]) & ~barrier
    ground &= ~outside_of(kinds)
    count, labels = cv2.connectedComponents(ground.astype(np.uint8), connectivity=4)
    rooms = []

    for label in range(1, count):
        piece = labels == label
        area = piece.sum() * CELL * CELL

        if area < ROOM_SMALLEST:
            continue

        rim = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~piece
        rim &= ~np.isin(kinds, ["floor", "object"]) | barrier
        closed = barrier[rim].mean() if rim.any() else 0.0
        rooms.append({"mask": piece, "area": round(float(area), 1), "enclosed": round(float(closed), 2),
                      "is_room": bool(closed >= ENCLOSED)})

    rooms.sort(key=lambda r: -r["area"])
    number = 0

    for room in rooms:
        if room["is_room"]:
            number += 1
            room["name"] = f"Room {number}"
        else:
            room["name"] = ""

    return rooms


def bodies(kind, firm, sightings, spans, points, picture, sheet, top):
    """A thing's body, from the scan itself. Its sightings' cubes say where
    it is; the scan says how far it is solid. Inside the cubes' rectangle
    (GROW cells wider), every cell whose scan surface stands at the thing's
    own height is part of it; where the floor shows through, it is air. Air
    splits it: each piece holding some of its cubes is a thing of its own
    if CONFIRM pictures still see that piece. Thin upright things (doors,
    TVs) can't be filled from above: they are only their cubes."""
    centres = (firm + 0.5) * THING_CELL
    high = float(np.percentile(centres[:, 2], 98) + THING_CELL / 2)
    row, col, good = sheet.cells(centres[:, :2])
    own = np.zeros((sheet.rows, sheet.cols), bool)
    own[row, col] = True

    if not own.any():
        return []

    stands = (top >= max(FLOOR_TOP, 0.3 * high)) & (top <= high + 0.3)

    if kind in THIN:
        body = cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    elif kind not in BIG:
        # Small things (a chair, a sink): their own cubes, filled a little
        # round them, so a chair can't take in the table it stands at.
        near = cv2.dilate(own.astype(np.uint8), np.ones((2 * GROW + 1, 2 * GROW + 1), np.uint8)).astype(bool)
        body = (stands & near) | own
    else:
        rows, cols = np.nonzero(own)
        (cx, cy), (a, b), angle = cv2.minAreaRect(np.c_[cols, rows].astype(np.float32))
        box = np.zeros((sheet.rows, sheet.cols), np.uint8)
        edge = cv2.boxPoints(((cx, cy), (a + 1 + 2 * GROW, b + 1 + 2 * GROW), angle))
        cv2.fillPoly(box, [np.round(edge).astype(np.int32)], 1)
        body = (stands & box.astype(bool)) | own

    count, labels = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    piece_of = np.zeros(len(firm), int)
    piece_of[good] = labels[row, col]
    belongs = np.zeros(len(sightings), int)

    for n, span in enumerate(spans):
        r, c, _ = sheet.cells(points[span, :2])
        hit = labels[r, c]
        hit = hit[hit > 0]
        belongs[n] = np.bincount(hit).argmax() if len(hit) else 0

    out = []

    for piece in np.unique(piece_of[piece_of > 0]):
        mine = sightings[belongs == piece]

        if len(np.unique(picture[mine])) < CONFIRM:
            continue

        cells = labels == piece
        rows, cols = np.nonzero(cells)
        out.append({"kind": kind, "cubes": firm[piece_of == piece], "sightings": mine, "body": cells,
                    "own": own & cells,
                    "high": high, "centre": sheet.low + (np.array([cols.mean(), rows.mean()]) + 0.5) * CELL})

    return out


def things_from(path, place, cut, sheet, top):
    """scan_objects.py's sightings, placed, gathered into things. Each
    sighting is points on one outline in one picture; its middle is where
    it says the thing is. Sightings of a kind whose middles fall within
    REACH of each other are one thing -- taken densest first, so a row of
    chairs comes apart chair by chair -- if CONFIRM pictures agree. Its
    shape: the cubes enough of its sightings put points in; its size, their
    footprint (the smallest turned rectangle round them) and height.
    Points below FLOOR_TOP are floor, not the thing."""
    got = np.load(path)
    words = [str(w) for w in got["words"]]
    group = {w: g for g, ws in SHOW.items() for w in ws}
    points = place(got["points"].astype(np.float64))
    owner, label, conf, picture = got["owner"], got["label"], got["conf"], got["picture"]
    keep = (points[:, 2] > FLOOR_TOP) & (points[:, 2] < cut)
    points, owner = points[keep], owner[keep]
    order = np.argsort(owner, kind="stable")
    points, owner = points[order], owner[order]
    starts = np.searchsorted(owner, np.arange(len(label) + 1))
    middle = np.full((len(label), 3), np.nan)

    for k in range(len(label)):
        if starts[k + 1] - starts[k] >= 8:
            middle[k] = np.median(points[starts[k]:starts[k + 1]], axis=0)

    kind_of = np.array([group.get(words[k], words[k]) for k in label])
    things = []

    for kind in sorted(set(kind_of)):
        mine = np.flatnonzero((kind_of == kind) & np.isfinite(middle[:, 0]))

        if len(mine) < CONFIRM:
            continue

        reach = REACH.get(kind, 0.5)
        xy = middle[mine, :2]
        near = np.linalg.norm(xy[:, None] - xy[None], axis=2) < reach
        left = np.ones(len(mine), bool)

        while left.any():
            seed = np.flatnonzero(left)[np.argmax((near[left][:, left]).sum(axis=1))]
            centre = np.median(xy[near[seed] & left], axis=0)
            members = left & (np.linalg.norm(xy - centre, axis=1) < reach)
            members[seed] = True
            left &= ~members
            sightings = mine[members]

            if len(np.unique(picture[sightings])) < CONFIRM:
                continue

            # Its shape: cubes enough of its sightings reached.
            spans = [np.arange(starts[k], starts[k + 1]) for k in sightings]
            who = np.concatenate([np.full(len(sp), n) for n, sp in enumerate(spans)])
            cube = np.floor(points[np.concatenate(spans)] / THING_CELL).astype(np.int64)
            pairs = np.unique(np.c_[cube, who], axis=0)
            cubes, count = np.unique(pairs[:, :3], axis=0, return_counts=True)
            firm = cubes[count >= max(2, FIRM_SHARE * len(sightings))]

            if len(firm) < 4:
                firm = cubes[count >= 2]

            if len(firm) < 4:
                continue

            things.extend(bodies(kind, firm, sightings, spans, points, picture, sheet, top))

    # One thing found twice: two kinds on the same body (the one seen in
    # more pictures keeps it), a small thing with its middles within reach,
    # or a big thing whose pieces touch with no air between (a bed seen as
    # two halves).
    # The ten shown kinds first: a vase seen in more pictures than the table
    # it stands on must not take the table in.
    things.sort(key=lambda t: (t["kind"] not in SHOW, -len(np.unique(picture[t["sightings"]]))))
    kept = []
    near = np.ones((2 * TOUCH + 1, 2 * TOUCH + 1), np.uint8)
    step = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    def standing_at(high):
        return (top >= max(FLOOR_TOP, 0.3 * high)) & (top <= high + 0.3)

    def joined(a, b):
        """Two pieces of one big thing: the scan stands at their height all
        the way from one to the other (no floor showing), within BRIDGE."""
        solid = standing_at(max(a["high"], b["high"])) | b["body"]
        grown = a["body"]

        for _ in range(BRIDGE):
            more = cv2.dilate(grown.astype(np.uint8), step).astype(bool) & (solid | grown)

            if (more & b["body"]).any():
                return True
            if (more == grown).all():
                return False

            grown = more

        return False

    for thing in things:
        same = None

        for other in kept:
            # Two kinds: the smaller one's YOLOE points mostly on the bigger
            # one's filled body (a "table" on a sofa is the sofa) -- except
            # kinds that really stand in each other's outlines (chairs round
            # a table). One kind: the bodies.
            if {thing["kind"], other["kind"]} in TOGETHER:
                overlap = 0.0
            elif thing["kind"] != other["kind"]:
                small, large = sorted((thing, other), key=lambda t: t["body"].sum())
                overlap = (small["own"] & large["body"]).sum() / max(small["own"].sum(), 1)
            else:
                overlap = (thing["body"] & other["body"]).sum() / max(min(thing["body"].sum(), other["body"].sum()), 1)

            if overlap >= SAME_THING:
                same = other
            elif thing["kind"] == other["kind"]:
                if thing["kind"] in THIN:
                    grown = cv2.dilate(thing["body"].astype(np.uint8), near).astype(bool)
                    same = other if (grown & other["body"]).any() else None
                elif thing["kind"] in BIG:
                    same = other if joined(thing, other) else None
                else:
                    close = np.linalg.norm(thing["centre"] - other["centre"]) < REACH.get(thing["kind"], 0.5)
                    same = other if close else None

            if same is not None:
                break

        if same is None:
            kept.append(thing)
        elif thing["kind"] != same["kind"]:
            same.setdefault("also", set()).add(thing["kind"])
        else:
            same["cubes"] = np.unique(np.r_[same["cubes"], thing["cubes"]], axis=0)
            same["sightings"] = np.union1d(same["sightings"], thing["sightings"])
            same["body"] = same["body"] | thing["body"]
            same["own"] = same["own"] | thing["own"]
            same["high"] = max(same["high"], thing["high"])

            if same["kind"] in BIG and same["kind"] not in THIN:
                # The scan between the pieces is the thing too.
                rows, cols = np.nonzero(same["body"])
                box = np.zeros(same["body"].shape, np.uint8)
                cv2.fillPoly(box, [np.round(cv2.boxPoints(cv2.minAreaRect(
                    np.c_[cols, rows].astype(np.float32)))).astype(np.int32)], 1)
                same["body"] |= standing_at(same["high"]) & box.astype(bool)

    # A thing's filled body gives up the cells where another thing's own
    # points are (the chairs round a table are not the table).
    for thing in kept:
        others = np.zeros_like(thing["own"])

        for other in kept:
            if other is not thing:
                others |= other["own"]

        thing["body"] = (thing["body"] & ~others) | thing["own"]

    out = []
    small = 0

    for thing in kept:
        rows, cols = np.nonzero(thing["body"])
        (cx, cy), (a, b), angle = cv2.minAreaRect(np.c_[cols, rows].astype(np.float32))
        c0, c1, r0, r1 = cols.min(), cols.max(), rows.min(), rows.max()

        # Along the walls (the map is turned to them) unless the thing
        # clearly stands turned.
        if (c1 - c0 + 1) * (r1 - r0 + 1) <= FIT * (a + 1) * (b + 1):
            box = np.array([[c0 - 0.5, r0 - 0.5], [c1 + 0.5, r0 - 0.5], [c1 + 0.5, r1 + 0.5], [c0 - 0.5, r1 + 0.5]])
            a, b, angle = c1 - c0 + 1, r1 - r0 + 1, 0.0
        else:
            box = cv2.boxPoints(((cx, cy), (a + 1, b + 1), angle))
            a, b = a + 1, b + 1

        corners = sheet.low + (box + 0.5) * CELL
        long, short = sorted((a * CELL, b * CELL), reverse=True)
        least = LEAST.get(thing["kind"])

        if least and (long < least[0] or short < least[1]):
            small += 1
            continue

        kind = thing["kind"]
        thin = kind in THIN
        surface = top[rows, cols]
        height = thing["high"] if thin else float(np.clip(np.percentile(surface, 95), FLOOR_TOP, thing["high"] + 0.3))
        centres = (thing["cubes"] + 0.5) * THING_CELL
        fill = np.c_[sheet.low[0] + (cols + 0.5) * CELL, sheet.low[1] + (rows + 0.5) * CELL, surface]
        sightings = thing["sightings"]
        out.append({
            "kind": kind,
            "shown": kind in SHOW,
            "xy": np.round(corners.mean(axis=0), 3).tolist(),
            "size": [round(float(long), 2), round(float(short), 2)],
            "height": round(height, 2),
            "angle": round(float(angle if a >= b else angle + 90), 1),
            "corners": np.round(corners, 3).tolist(),
            "solid": round(float(len(rows) / (a * b)), 2),
            "pictures": int(len(np.unique(picture[sightings]))),
            "confidence": round(float(conf[sightings].mean()), 2),
            "words": sorted({words[k] for k in label[sightings]}),
            "also": sorted(thing.get("also", ())),
            "cubes": np.round(centres, 2).ravel().tolist() if kind in SHOW else [],
            "fill": np.round(fill, 2).ravel().tolist() if kind in SHOW and not thin else [],
        })

    if small:
        print(f"  things     {small} dropped as too small for their kind ({', '.join(LEAST)})")

    out.sort(key=lambda t: (not t["shown"], t["kind"], -t["pictures"]))

    for n, thing in enumerate(out):
        thing["id"] = n

    return out


def footprint(mask):
    """A patch of cells' length and width (its smallest turned rectangle), m."""
    rows, cols = np.nonzero(mask)
    _, (a, b), _ = cv2.minAreaRect(np.c_[cols, rows].astype(np.float32))

    return sorted((round(float((a + 1) * CELL), 1), round(float((b + 1) * CELL), 1)), reverse=True)


def corners_of(mask, sheet):
    """That rectangle's four corners, in metres (for the viewer to draw)."""
    rows, cols = np.nonzero(mask)
    (cx, cy), (a, b), angle = cv2.minAreaRect(np.c_[cols, rows].astype(np.float32))
    box = cv2.boxPoints(((cx, cy), (a + 1, b + 1), angle))

    return np.round(sheet.low + (box + 0.5) * CELL, 3).tolist()


def outline_of(mask, sheet):
    """A patch of cells' own edge, as the floor plan colours it (corners
    every turn of it, straight runs kept straight to 15 cm), in metres."""
    edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = cv2.approxPolyDP(max(edges, key=cv2.contourArea), 0.15 / CELL, True)[:, 0, :].astype(float)

    return np.round(sheet.low + (edge + 0.5) * CELL, 3).tolist()


def own_spot(raw, floor, cut):
    """Where the map is placed, from the drone's own scan alone. The dock
    (where it was switched on) is the origin, as it is for the drone. The
    turn lays the scan's main wall direction (straight lines through its
    tall surface) along the page; of the four turns that do, the one that
    leaves the house wider than tall, then the one nearest the drone's
    first forward pointing up the page."""
    p = raw["p"].astype(np.float64)
    solid = (raw["c"][:, 3] >= SOLID) & (raw["s"].max(axis=1) <= FINEST)
    z = p[:, 2] - floor
    forward_up = math.pi / 2              # its own +x up the page
    tall = unturn(p[solid & (z > 1.2) & (z < cut), :2], forward_up)
    corner = np.percentile(tall, 0.5, axis=0)
    cell = np.floor((tall - corner) / CELL).astype(int)
    keep = (cell >= 0).all(axis=1) & (cell < 2000).all(axis=1)
    grid = np.zeros(cell[keep].max(axis=0)[::-1] + 1, np.uint8)
    grid[cell[keep, 1], cell[keep, 0]] = 1
    way = wall_direction(grid)            # the walls' angle on the page, 0-90 degrees
    straighten = -(((way + math.pi / 4) % (math.pi / 2)) - math.pi / 4)
    body = p[solid & (z > -0.3) & (z < cut), :2]
    best = None

    for k in range(4):
        turn_by = straighten + k * math.pi / 2
        span = np.ptp(np.percentile(unturn(body, forward_up + turn_by), [1, 99], axis=0), axis=0)
        score = (span[0] < span[1], abs(((turn_by + math.pi) % (2 * math.pi)) - math.pi))

        if best is None or score < best[0]:
            best = (score, forward_up + turn_by)

    angle = best[1]
    start = np.zeros(2)
    print(f"  placed     dock at the origin; walls at {math.degrees(way):.1f} deg turned straight "
          f"(map turned {math.degrees(angle - forward_up):+.1f} deg from its first forward)")

    return (lambda xy: unturn(xy, angle) + start), angle, start


def name_rooms(sheet, rooms, things):
    """Each room named by what is in it (the glasses' way): every thing
    whose middle is in the room adds its EVIDENCE; the kind with the most,
    if at least NAMED_FROM, names it. Nothing to go on: narrow and long is
    a hallway, anything else stays "Room N". Names that repeat are
    numbered, biggest first."""
    for room in rooms:
        room["size"] = footprint(room["mask"])
        room["corners"] = corners_of(room["mask"], sheet)
        room["outline"] = outline_of(room["mask"], sheet)
        room["things"] = []

    # Each thing counts for the room under its middle -- or, when its middle
    # is on a wall line (a fridge set into the wall), the room with the most
    # floor within ROOM_REACH of it.
    which = np.zeros((sheet.rows, sheet.cols), np.int32)

    for n, room in enumerate(rooms):
        which[room["mask"]] = n + 1

    reach = int(round(ROOM_REACH / CELL))

    for thing in things:
        col = int((thing["xy"][0] - sheet.low[0]) / CELL)
        row = int((thing["xy"][1] - sheet.low[1]) / CELL)

        if not (0 <= row < sheet.rows and 0 <= col < sheet.cols):
            continue

        n = which[row, col] - 1

        if n < 0:
            around = which[max(row - reach, 0):row + reach + 1, max(col - reach, 0):col + reach + 1]
            around = around[around > 0]
            n = np.bincount(around).argmax() - 1 if len(around) else -1

        if n >= 0:
            rooms[n]["things"].append(thing["kind"])
            thing["room"] = int(n)

    count = {}

    for room in rooms:
        if not room["is_room"]:
            room["kind"] = ""
            continue

        score = {}

        for kind in room["things"]:
            for name, weight in EVIDENCE.get(kind, {}).items():
                score[name] = score.get(name, 0.0) + weight

        best = max(score, key=score.get) if score else None
        long, short = room["size"]

        if best and score[best] >= NAMED_FROM:
            room["kind"] = best
        elif short <= HALLWAY_WIDTH and room["area"] >= HALLWAY_LENGTH * short * short:
            room["kind"] = "hallway"
        else:
            room["kind"] = "room"

        count[room["kind"]] = count.get(room["kind"], 0) + 1

    seen = {}

    for room in rooms:
        if not room["is_room"]:
            continue

        kind = room["kind"]
        seen[kind] = seen.get(kind, 0) + 1
        base = kind[0].upper() + kind[1:]
        room["name"] = f"{base} {seen[kind]}" if count[kind] > 1 or kind == "room" else base


def floor_plan(sheet, kinds, rooms):
    cells = np.zeros((sheet.rows, sheet.cols, 3), np.uint8)
    cells[:] = PAPER
    cells[kinds == "floor"] = (232, 230, 226)
    cells[kinds == "object"] = (232, 230, 226)
    tints = iter(ROOM_TINTS * 10)

    for room in rooms:
        if room["is_room"]:
            cells[room["mask"]] = next(tints)

    cells[kinds == "object"] = (cells[kinds == "object"] * 0.82).astype(np.uint8)
    cells[kinds == "tall thing"] = SEMANTIC["tall thing"]
    cells[kinds == "wall"] = SEMANTIC["wall"]
    cells[kinds == "doorway"] = SEMANTIC["doorway"]
    picture = sheet.picture(cells)

    for room in rooms:
        if not room["is_room"]:
            continue

        row, col = np.nonzero(room["mask"])
        at = (int(np.median(col) * sheet.scale) - 40, int((sheet.rows - np.median(row)) * sheet.scale))
        text(picture, room["name"], at, 0.55, thick=2)
        text(picture, f"{room['area']:.0f} m2", (at[0], at[1] + 22), 0.5)

        if room.get("size"):
            text(picture, f"{room['size'][0]:.1f} x {room['size'][1]:.1f} m", (at[0], at[1] + 42), 0.45)

    key(picture, sheet, [("wall", SEMANTIC["wall"]), ("doorway", SEMANTIC["doorway"]),
                         ("tall thing", SEMANTIC["tall thing"]), ("things on the floor", (190, 188, 185)),
                         ("room (75%+ walled)", ROOM_TINTS[0]), ("open floor", (232, 230, 226))],
        "floor plan")

    return picture


# ---------------------------------------------------------------------------

def views(cameras_file, place, turn_xy, out, wide=480, quality=78):
    """The pictures behind "What it saw": every other picture the scan was
    trained on, where the drone believed it stood, placed like the maps.
    Read from the training run's decoded picture album when it is still
    there (no PNG decoded twice), else from the flight's record."""
    cams = np.load(cameras_file)
    frames, c2w = cams["frames"], cams["c2w_brain"].astype(np.float64)
    width, height = int(cams["width"]), int(cams["height"])
    album = Path(cameras_file).parent / f"pictures_{width}x{height}.u8"
    pictures = (np.memmap(album, np.uint8, "r", shape=(len(frames), height, width, 3))
                if album.exists() and album.stat().st_size == len(frames) * height * width * 3 else None)
    record = Path(str(cams["record"]))
    shed = out / "views"
    shed.mkdir(parents=True, exist_ok=True)

    for old in shed.glob("*.jpg"):
        old.unlink()

    keep = list(range(0, len(frames), 2))
    tall = int(round(height * wide / width))

    for n, i in enumerate(keep):
        if pictures is not None:
            # The album holds each picture exactly as the PNG decodes.
            raw = np.asarray(pictures[i])
        else:
            raw = cv2.imdecode(np.load(record / "frames" / f"{int(frames[i]):05d}.npz")["left_png"],
                               cv2.IMREAD_COLOR)

        # The recorder's PNGs hold RGB; a jpg is written from BGR.
        raw = raw[..., ::-1]
        small = cv2.resize(raw, (wide, tall), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(shed / f"{n:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, quality])

    eyes = place(c2w[keep, :3, 3])
    looks = c2w[keep, :3, 2]
    looks = np.c_[turn_xy(looks[:, :2]), looks[:, 2]]
    looks /= np.maximum(np.linalg.norm(looks, axis=1, keepdims=True), 1e-9)
    (out / "views.json").write_text(json.dumps({
        "count": len(keep), "size": [wide, tall], "poses": "brain",
        "eye": np.round(eyes, 3).ravel().tolist(), "look": np.round(looks, 4).ravel().tolist(),
        "frame": [int(frames[i]) for i in keep]}))
    print(f"  pictures   {len(keep):,} for 'What it saw' ({'from the training album' if pictures is not None else 'decoded from the record'})")


def main(args):
    began = last = time.time()
    took = {}

    def tick(what):
        nonlocal last
        now = time.time()
        took[what] = round(now - last, 2)
        last = now

    fields = json.loads((Path(args.drone) / "map.json").read_text())
    ceiling = float(fields.get("ceiling_height") or 2.6)
    cut = ceiling - 0.15

    raw = np.fromfile(Path(args.splat).expanduser(), dtype=BLOB)
    surface = (raw["c"][:, 3] >= SOLID) & (raw["s"].max(axis=1) <= FINEST)
    floor = floor_level(raw["p"][surface, 2].astype(np.float64))
    bring, angle, start = own_spot(raw, floor, cut)
    web = Path(args.web)
    web.mkdir(parents=True, exist_ok=True)
    place_web_splat(args.splat, str(web) + ".splat", angle, start, floor)

    # From here on, the scan exactly as the Scan view shows it.
    blobs = np.fromfile(str(web) + ".splat", dtype=BLOB)
    xyz = blobs["p"].astype(np.float64)
    flat = footprints(blobs)
    rgb, alpha, scales = blobs["c"][:, :3], blobs["c"][:, 3], blobs["s"].astype(np.float64)
    path = bring(np.array(fields["path"], float)[:, :2])
    print(f"{fields['name']}: {len(blobs):,} blobs, {surface.sum():,} solid surface; floor at "
          f"{floor * 100:+.0f} cm; ceiling cut at {cut:.2f} m")

    # The dock: where it was switched on (its own origin), facing its own +x.
    dock = {"xy": start.round(3).tolist(), "facing": unturn(np.array([[1.0, 0.0]]), angle)[0].round(4).tolist(),
            "size": DOCK}

    # The sheet: where the scan's surface is (a few stray far blobs aside).
    solid = xyz[surface & (xyz[:, 2] < cut) & (xyz[:, 2] > -0.3)]
    low = np.percentile(solid[:, :2], 0.2, axis=0) - EDGE
    high = np.percentile(solid[:, :2], 99.8, axis=0) + EDGE
    sheet = Sheet(low, high)

    # What is in each cell. Seen: anything the photo shows there. Standing
    # and how high: only the solid surface blobs, so haze does not count.
    # Each blob covers its own measured size, as the photo draws it.
    shows = (alpha >= SHOWN) & (scales.max(1) <= 0.15) & (xyz[:, 2] < cut) & (xyz[:, 2] > -0.3)
    hard = surface & (xyz[:, 2] < cut) & (xyz[:, 2] > -0.3)
    some = lambda keep: tuple(v[keep] for v in flat)
    tick("place")
    # Three passes over the blobs make every flat map: what shows (seen, and
    # the height where nothing solid is), what stands, how high the solid is.
    shown_top = sheet.cover(xyz[shows], some(shows))
    seen = shown_top > -1
    up = hard & (xyz[:, 2] >= FLOOR_TOP) & (xyz[:, 2] < DOOR_HEAD)
    standing = sheet.cover(xyz[up], some(up)) > -1
    top = sheet.cover(xyz[hard], some(hard))
    top = np.where(top > -1, top, shown_top)
    tall = standing & (top >= WALL_TOP)
    thick = int(math.ceil(NARROW / CELL)) + 1
    wide = cv2.morphologyEx(tall.astype(np.uint8), cv2.MORPH_OPEN, np.ones((thick, thick), np.uint8)).astype(bool)

    kinds = np.full((sheet.rows, sheet.cols), "unseen", object)
    kinds[seen] = "floor"
    kinds[seen & ~standing & (top >= DOOR_HEAD)] = "doorway"
    kinds[standing] = "object"
    kinds[tall & wide] = "tall thing"
    kinds[tall & ~wide] = "wall"
    a = CELL * CELL
    tally = {k: round(float((kinds == k).sum() * a), 1) for k in SEMANTIC}
    print("  cells (m2): " + ", ".join(f"{k} {v}" for k, v in tally.items()))
    tick("cells (shared by every flat map)")

    # Photo.
    write(web / "4_topdown_photo.png", with_dock(photo(sheet, xyz, rgb, flat, alpha, scales, cut), sheet, dock))
    tick("photo")

    # Height.
    write(web / "7_height.png", with_dock(height_map(sheet, np.where(seen, top, -1), cut), sheet, dock))
    tick("height")

    # Occupancy.
    cells = np.zeros((sheet.rows, sheet.cols, 3), np.uint8)
    cells[:] = UNSEEN
    cells[seen] = (255, 255, 255)
    cells[standing] = (20, 20, 20)
    cells[:, int(round((high[0] - low[0]) / CELL)):] = PAPER
    picture = sheet.picture(cells)
    key(picture, sheet, [("occupied", (20, 20, 20)), ("free", (255, 255, 255)), ("not seen", UNSEEN)],
        "occupancy")
    text(picture, f"occupied: scan between {FLOOR_TOP * 100:.0f} cm", (sheet.key_x(), 190))
    text(picture, f"and {DOOR_HEAD:.1f} m", (sheet.key_x(), 212))
    write(web / "6_occupancy.png", with_dock(picture, sheet, dock))
    print(f"  occupancy  {(seen & ~standing).sum() * a:.0f} m2 free, {standing.sum() * a:.0f} m2 occupied")
    tick("occupancy")

    # Semantic.
    cells = np.zeros((sheet.rows, sheet.cols, 3), np.uint8)

    for kind, colour in SEMANTIC.items():
        cells[kinds == kind] = colour

    cells[:, int(round((high[0] - low[0]) / CELL)):] = PAPER
    picture = sheet.picture(cells)
    key(picture, sheet, [("wall: > 2 m, thin", SEMANTIC["wall"]),
                         ("tall thing: > 2 m, wide", SEMANTIC["tall thing"]),
                         ("object", SEMANTIC["object"]),
                         ("doorway: wall above", SEMANTIC["doorway"]),
                         ("floor", SEMANTIC["floor"]), ("not seen", UNSEEN)], "semantic")
    write(web / "8_semantic.png", with_dock(picture, sheet, dock))
    tick("semantic")

    # Floor plan, its rooms named by the things in them when there are any.
    rooms = rooms_of(sheet, kinds)
    things = []

    if args.things:
        things = things_from(args.things, lambda p: np.c_[bring(p[:, :2]), p[:, 2] - floor], cut, sheet, top)

    name_rooms(sheet, rooms, things)
    tally_things = {}

    for kind in SHOW:
        tally_things[kind] = sum(1 for t in things if t["kind"] == kind)

    if things:
        shown = [t for t in things if t["shown"]]
        print("  things     " + ", ".join(f"{k} {v}" for k, v in tally_things.items())
              + f"  (+{len(things) - len(shown)} other things, for naming rooms only)")
        (web / "things.json").write_text(json.dumps({"things": shown, "show": SHOW}))
        things_shown = len(shown)
        tick("things")

    # The whole house: the floor inside its walls, and its outline with them.
    inside = ~outside_of(kinds)
    house = {"floor_m2": round(float(sum(r["area"] for r in rooms)), 1),
             "outline_m2": round(float(inside.sum() * CELL * CELL), 1),
             "size": footprint(inside), "corners": corners_of(inside, sheet)}
    print(f"  house      {house['floor_m2']} m2 of floor inside the walls, {house['outline_m2']} m2 with them, "
          f"{house['size'][0]} x {house['size'][1]} m")
    write(web / "5_floor_plan.png", with_dock(floor_plan(sheet, kinds, rooms), sheet, dock))
    real = [r for r in rooms if r["is_room"]]
    print(f"  rooms      {len(real)} rooms (75%+ walled): "
          + ", ".join(f"{r['area']:.0f}" for r in real) + " m2; "
          + f"{len(rooms) - len(real)} open floor areas")
    tick("floor plan")

    # The cells themselves, for comparing two maps of one house later
    # (tools/map_compare.py): what each cell is, and how high the scan is.
    codes = np.zeros(kinds.shape, np.uint8)

    for code, kind in enumerate(CELL_KINDS):
        codes[kinds == kind] = code

    edge = int(round((high[0] - low[0]) / CELL))
    np.savez_compressed(web / "cells.npz", kinds=codes[:, :edge], top=np.where(seen, top, -1)[:, :edge].astype(np.float16),
                        low=low, cell=CELL, names=np.array(CELL_KINDS))
    shed = set((args.skip or "").split(","))
    old_details = json.loads((web / "map.json").read_text()) if (web / "map.json").exists() else {}

    # The grey 3D: one surface through the solid blobs.
    if "grey" in shed and (web / "grey.bin").exists():
        corners = old_details.get("counts", {}).get("grey", 0)
        print("  grey mesh  kept as it was (--skip grey)")
    elif args.depths:
        place = lambda p: np.c_[bring(p[:, :2]), p[:, 2] - floor]
        corners = fused_mesh(args.depths, place, web / "grey.bin")
    else:
        body = surface & (xyz[:, 2] > -0.3) & (xyz[:, 2] < ceiling + 0.1)
        corners = grey_mesh(xyz[body], alpha[body] / 255.0, low, high, ceiling + 0.1, web / "grey.bin")
    tick("grey 3D")

    if args.cameras and not ("pictures" in shed and (web / "views.json").exists()):
        views(args.cameras, lambda p: np.c_[bring(p[:, :2]), p[:, 2] - floor],
              lambda v: unturn(v, angle), web)
        tick("pictures")

    # What the viewer reads.
    count_of = lambda mask: cv2.connectedComponents(mask.astype(np.uint8))[0] - 1
    details = json.loads((web / "map.json").read_text()) if (web / "map.json").exists() else {}

    for old in ("help", "filled", "things", "doors"):
        details.pop(old, None)

    details.update({
        "name": fields["name"].split(" (")[0],
        "flat": ["4_topdown_photo.png", "5_floor_plan.png", "6_occupancy.png", "7_height.png",
                 "8_semantic.png"],
        "bounds": [low.tolist(), high.tolist()],
        "middle": ((low + high) / 2).tolist(),
        "ceiling": ceiling,
        "path": path.round(3).tolist(),
        "dock": dock,
        "counts": {"grey": int(corners)},
        "pixel": PIXEL,
        # How the drone's own frame was laid on the page (own_spot): map xy =
        # unturn(drone xy, angle) + start, map z = drone z - floor.
        "placed": {"angle": round(float(angle), 6), "start": start.round(3).tolist(), "floor": round(float(floor), 4)},
        "rooms": [{"name": r["name"], "kind": r.get("kind", ""), "area": r["area"], "size": r.get("size"),
                   "corners": r.get("corners"), "outline": r.get("outline"),
                   "enclosed": r["enclosed"], "things": r.get("things", [])} for r in rooms],
        "house": house,
        "things": {"file": "things.json", "count": things_shown, "kinds": tally_things} if things else None,
        "scan_only": {"walls_m2": tally["wall"], "objects": count_of(kinds == "object"),
                      "doorways": count_of(kinds == "doorway")},
    })
    (web / "map.json").write_text(json.dumps(details))
    took["all"] = round(time.time() - began, 2)
    print(f"  written    {web}/ and {web}.splat")
    print("  took (s)   " + ", ".join(f"{k} {v}" for k, v in took.items()))

    if args.timing:
        Path(args.timing).write_text(json.dumps(took, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splat", required=True, help="the trained scan, as a .splat")
    parser.add_argument("--drone", required=True, help="the drone's export (for its path and ceiling)")
    parser.add_argument("--record", help="not used: the map is placed from the scan alone (kept so old "
                        "commands still run)")
    parser.add_argument("--web", required=True, help="the viewer's folder for this map")
    parser.add_argument("--depths", help="the scan's depth pictures (splat_depths.py) for the grey 3D")
    parser.add_argument("--cameras", help="the training set's cameras.npz: the pictures for 'What it saw'")
    parser.add_argument("--skip", help="grey,pictures: keep those as they are, when already made (quick re-runs)")
    parser.add_argument("--timing", help="write how long each map took here (json)")
    parser.add_argument("--things", help="scan_objects.py's sightings: objects, and rooms named by them")
    main(parser.parse_args())
