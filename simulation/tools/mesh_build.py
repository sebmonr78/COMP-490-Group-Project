"""Turn the replica's points into a clean surface: the Grey and Stylized 3D.

A point cloud is not a room. It is speckled, it has 4 cm crumbs floating in
mid-air where depth guessed wrong, and furniture comes out furry. This makes
it a surface, with Open3D doing the heavy lifting -- no new system:

    1. the ceiling comes off, so the rooms can be seen into
    2. points are thinned to one per voxel: the replica already did this at
       5 cm, but the world-frame cloud has every view's copy of the same wall
    3. crumbs go: a point with almost no neighbours is noise, and a whole
       island of fewer than `min_island` points is a phantom, not furniture
    4. normals are pointed back towards the drone -- a surface faces the
       sensor that saw it, which is what makes the reconstruction close
    5. Poisson reconstruction makes a watertight surface, and the parts it
       had to invent (low density, far from any real point) are cut away
    6. Taubin smoothing takes the fur off without shrinking the room

Written beside the export it came from, as mesh.ply, and rendered twice:
grey for structure, colour for the stylized view.

    python tools/mesh_build.py --map viewer/data/my_apartment_full
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_check import STAGE, project  # noqa: E402

VOXEL = 0.04              # metres: one point per cube of this size
NEIGHBOURS = 6            # fewer neighbours than this within RADIUS: noise
RADIUS = 0.14
ISLAND = 0.18             # metres: points this close are the same island
MIN_ISLAND = 120          # an island smaller than this is a phantom
DEPTH = 10                # Poisson's detail: 10 is about 2 cm here
TRIM = 0.04               # the least-supported this share of the surface goes
TRIANGLES = 90_000        # after simplifying: enough for a room, few enough to draw
SMOOTH = 6                # Taubin passes

# Finding the ceiling. A ceiling is not "everything above 1.4 m" -- it is a
# flat surface lying over your head, and it sits at a different height in a
# hallway, a bedroom and a stairwell. So it is measured, square by square.
HEAD = 1.30               # metres: "above you" starts here
FLAT = 0.80               # |up| of the normal above this: a horizontal surface
BAND = 0.20               # metres: one ceiling surface is about this thick
PATCH = 0.50              # metres: the ceiling's height is measured per square
ENOUGH = 6                # points in a square's top band before it counts
CLEARANCE = 0.12          # cut this far under it, to take the join with the wall


def load(where):
    fields = json.loads((where / "map.json").read_text())
    points = np.frombuffer((where / "points.f32").read_bytes(), np.float32).reshape(-1, 3)
    colours = np.frombuffer((where / "colours.u8").read_bytes(), np.uint8).reshape(-1, 3)
    flags = np.frombuffer((where / "flags.u8").read_bytes(), np.uint8)

    return fields, points, colours, flags


def clean(points, colours, keep_ceiling, say):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colours.astype(np.float64) / 255.0)

    before = len(cloud.points)
    cloud = cloud.voxel_down_sample(VOXEL)
    say(f"thinned      {before:,} -> {len(cloud.points):,} points at {VOXEL} m")

    cloud, _ = cloud.remove_radius_outlier(nb_points=NEIGHBOURS, radius=RADIUS)
    say(f"crumbs off   {len(cloud.points):,} points left")

    # Islands: a floating square of depth noise is its own little cluster,
    # far from the walls and the floor. Real furniture touches the floor,
    # so it joins the one big island.
    labels = np.array(cloud.cluster_dbscan(eps=ISLAND, min_points=8, print_progress=False))
    keep = np.zeros(len(labels), bool)
    islands = 0

    for label in range(labels.max() + 1):
        members = labels == label

        if members.sum() >= MIN_ISLAND:
            keep |= members
            islands += 1

    cloud = cloud.select_by_index(np.flatnonzero(keep))
    say(f"islands      {islands} kept, {len(cloud.points):,} points")

    return cloud


def _fill_holes(height, known, rounds=80):
    """Give every square a ceiling height, by growing the known ones outward.

    A square under a lamp or a doorway sees no ceiling of its own. Leaving it
    out would leave a stub of wall standing there, so it borrows the height
    of its neighbours -- which is also why varying heights still work: the
    borrowing is local, never one number for the whole house.
    """
    work = np.where(known, height, 0).astype(np.float32)
    mask = known.astype(np.float32)
    kernel = np.ones((3, 3), np.float32)

    for _ in range(rounds):
        if mask.all():
            break

        total = cv2.filter2D(work * mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        count = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        fresh = (count > 0) & (mask == 0)

        work[fresh] = (total / np.maximum(count, 1))[fresh]
        mask[fresh] = 1

    return work, mask > 0


def ceiling_off(cloud, say):
    """Find the ceiling by its shape and cut it off.

    The rule is the plain one: a ceiling is the surface lying flat above your
    head -- it stops you going up, the way a wall stops you going sideways.
    So: look only at points over head height whose surface is horizontal,
    take the highest such surface in each half-metre square, and cut the
    cloud there. Height is never assumed: it is read off the house, square
    by square, so a 2.4 m bedroom and a 3.2 m stairwell both come off
    cleanly and nothing that belongs to the room goes with them.
    """
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.2, max_nn=30))

    points = np.asarray(cloud.points)
    normals = np.asarray(cloud.normals)

    corner = points[:, :2].min(axis=0)
    cols = int(np.ceil((points[:, 0].max() - corner[0]) / PATCH)) + 1
    rows = int(np.ceil((points[:, 1].max() - corner[1]) / PATCH)) + 1

    square = np.floor((points[:, :2] - corner) / PATCH).astype(np.int64)
    cell = square[:, 1] * cols + square[:, 0]

    overhead = (points[:, 2] > HEAD) & (np.abs(normals[:, 2]) > FLAT)

    if overhead.sum() < ENOUGH:
        say("ceiling      none found, nothing cut")
        return cloud, None

    # The highest horizontal surface in each square...
    top = np.full(rows * cols, -np.inf, np.float64)
    np.maximum.at(top, cell[overhead], points[overhead, 2])

    # ...and the band of points sitting on it, which is the ceiling itself.
    on_top = overhead.copy()
    on_top[overhead] = points[overhead, 2] >= top[cell[overhead]] - BAND

    count = np.zeros(rows * cols, np.int64)
    total = np.zeros(rows * cols, np.float64)
    np.add.at(count, cell[on_top], 1)
    np.add.at(total, cell[on_top], points[on_top, 2])

    found = count >= ENOUGH
    height = np.where(found, total / np.maximum(count, 1), 0.0)

    height, _ = _fill_holes(height.reshape(rows, cols), found.reshape(rows, cols))

    # The top of a tall wardrobe is flat and over your head too, and in its
    # own square it is the highest thing there -- so it would be taken for
    # the ceiling and sliced off. It gives itself away by being lower than
    # the squares all around it, which a real ceiling never is.
    neighbours = cv2.medianBlur(height, 5)
    height = np.where(height < neighbours - 0.30, neighbours, height)

    cut = height.reshape(-1) - BAND / 2 - CLEARANCE
    keep = points[:, 2] < cut[cell]

    measured = height.reshape(-1)[found] if found.any() else np.array([0.0])
    say(f"ceiling      {found.sum()} squares measured, "
        f"{measured.min():.2f}-{measured.max():.2f} m "
        f"(median {np.median(measured):.2f} m)")
    say(f"ceiling off  {int(keep.sum()):,} points left of {len(points):,}")

    return cloud.select_by_index(np.flatnonzero(keep)), {
        "origin": [round(float(corner[0]), 3), round(float(corner[1]), 3)],
        "patch": PATCH,
        "rows": rows,
        "cols": cols,
        "median": round(float(np.median(measured)), 3),
        "lowest": round(float(measured.min()), 3),
        "highest": round(float(measured.max()), 3),
        "heights": [[round(float(v), 3) for v in row] for row in height],
    }


def face_the_drone(cloud, path):
    """Point every normal back towards where the drone was.

    Poisson needs to know which side of a surface is the outside. A wall
    was seen from the room, so its normal belongs on the room's side: the
    nearest place the drone stood is the best answer available, and it
    needs no guessing about the shape.
    """
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.2, max_nn=30))

    if not path:
        cloud.orient_normals_towards_camera_location(cloud.get_center())
        return cloud

    where = np.array([[p[0], p[1], p[2] if len(p) > 2 else 0.15] for p in path])
    points = np.asarray(cloud.points)
    normals = np.asarray(cloud.normals)

    tree = o3d.geometry.KDTreeFlann(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(where)))

    for i, point in enumerate(points):
        _, index, _ = tree.search_knn_vector_3d(point, 1)
        towards = where[index[0]] - point

        if np.dot(normals[i], towards) < 0:
            normals[i] = -normals[i]

    cloud.normals = o3d.utility.Vector3dVector(normals)
    return cloud


def surface(cloud, say):
    mesh, density = o3d.pipelines.surface_reconstruction_poisson(cloud, depth=DEPTH) \
        if hasattr(o3d.pipelines, "surface_reconstruction_poisson") else \
        o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=DEPTH)

    density = np.asarray(density)
    say(f"surface      {len(mesh.triangles):,} triangles")

    # Poisson closes every hole, including the ones that should stay open --
    # a doorway, a window, the edge of what was mapped. Those invented
    # parts have almost no points under them.
    mesh.remove_vertices_by_mask(density < np.quantile(density, TRIM))

    # ...and it bulges outside the cloud entirely. Cut it back to the room.
    box = cloud.get_axis_aligned_bounding_box()
    mesh = mesh.crop(box)
    say(f"trimmed      {len(mesh.triangles):,} triangles")

    if len(mesh.triangles) > TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(TRIANGLES)

    # Decimation leaves slivers -- triangles with two vertices in the same
    # place. Smoothing divides by their size, and a sliver sends its corner
    # to infinity, which is how a whole mesh ends up undrawable.
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    mesh = mesh.filter_smooth_taubin(number_of_iterations=SMOOTH)

    lost = ~np.isfinite(np.asarray(mesh.vertices)).all(axis=1)

    if lost.any():
        mesh.remove_vertices_by_mask(lost)
        say(f"dropped      {int(lost.sum())} vertices that went to infinity")

    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    say(f"smoothed     {len(mesh.triangles):,} triangles, {SMOOTH} passes")

    return mesh


def facing_away(normals, yaw, tilt):
    """Which triangles have their back to the camera.

    Everything here is a closed solid, so a face pointing away is a face
    you cannot see -- it is the far side of the same wall. Drawn, it comes
    out as dark stripes across the floor and hatching on the walls, because
    a near underside is painted over a far top. So they are skipped.
    """
    cos, sin = np.cos(yaw), np.sin(yaw)
    turned_y = sin * normals[:, 0] + cos * normals[:, 1]

    return turned_y * np.sin(tilt) - normals[:, 2] * np.cos(tilt) >= 0


def draw(mesh, out, name, grey, yaw=0.6, tilt=0.95, cull=False, contrast=1.0):
    """Shaded triangles, far ones first. No display needed, so this works
    the same on a laptop, over ssh, and in a test."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    if not len(triangles):
        return None

    colours = (np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors()
               else np.full((len(vertices), 3), 0.72))
    normals = np.asarray(mesh.triangle_normals)

    # A single bad vertex would poison the frame it is drawn in, so any
    # triangle touching one is simply not drawn.
    sound = np.isfinite(vertices).all(axis=1)

    if not sound.all():
        drawable = sound[triangles].all(axis=1)
        triangles, normals = triangles[drawable], normals[drawable]

        if not len(triangles):
            return None

    if cull:
        seen = ~facing_away(normals, yaw, tilt)
        triangles, normals = triangles[seen], normals[seen]

        if not len(triangles):
            return None

    size = (1200, 1700)
    centre = vertices[sound].mean(axis=0)
    span = np.percentile(vertices[sound][:, :2], [1, 99], axis=0)
    scale = 0.80 * min(size[1] / max(span[1, 0] - span[0, 0], 1),
                       size[0] / max(span[1, 1] - span[0, 1], 1))

    safe = vertices if sound.all() else np.where(sound[:, None], vertices, centre)
    cols, rows, depth = project(safe, yaw, tilt, centre, scale, size)
    screen = np.stack([cols, rows], axis=1)

    # One light high and to the side, one soft fill, and a little ambient:
    # enough for a wall to read as flat and a sofa as round.
    key = np.clip(normals @ np.array([0.35, -0.55, 0.76]), 0, 1)
    fill = np.clip(normals @ np.array([-0.7, 0.45, 0.25]), 0, 1)
    # Low contrast when the colours themselves carry the information: a
    # photographed floor should look like that floor, not like that floor
    # in deep shadow.
    shade = (1.0 - 0.60 * contrast) + contrast * (0.46 * key + 0.16 * fill)

    face_colour = colours[triangles].mean(axis=1)

    if grey:
        level = face_colour @ np.array([0.299, 0.587, 0.114])
        face_colour = np.repeat((0.55 + 0.25 * level)[:, None], 3, axis=1)

    shaded = np.clip(face_colour * shade[:, None], 0, 1) * 255

    picture = np.full((*size, 3), STAGE, np.uint8)
    rasterise(picture, screen, depth, triangles, shaded)

    cv2.imwrite(str(out / name), picture[:, :, ::-1])
    return out / name


def rasterise(picture, screen, depth, triangles, shaded):
    """Draw the triangles, each pixel keeping only the nearest one.

    Sorting whole triangles back to front is not enough in a house: a chair
    behind a wall has its middle nearer than the wall's middle, so it gets
    painted over the wall and shows through it. Deciding per pixel instead,
    against a depth buffer, is what every real renderer does and it ends
    the problem for good.
    """
    rows, cols = picture.shape[:2]
    nearest = np.full((rows, cols), np.inf, np.float32)

    for index in range(len(triangles)):
        corner = triangles[index]
        x = screen[corner, 0].astype(np.float32)
        y = screen[corner, 1].astype(np.float32)

        left, right = int(max(np.floor(x.min()), 0)), int(min(np.ceil(x.max()) + 1, cols))
        top, bottom = int(max(np.floor(y.min()), 0)), int(min(np.ceil(y.max()) + 1, rows))

        if left >= right or top >= bottom:
            continue

        span = ((y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]))

        if abs(span) < 1e-6:
            continue

        px = np.arange(left, right, dtype=np.float32)[None, :]
        py = np.arange(top, bottom, dtype=np.float32)[:, None]

        # Barycentric: how much of each corner a pixel is made of. All
        # three shares positive means the pixel is inside the triangle.
        first = ((y[1] - y[2]) * (px - x[2]) + (x[2] - x[1]) * (py - y[2])) / span
        second = ((y[2] - y[0]) * (px - x[2]) + (x[0] - x[2]) * (py - y[2])) / span
        third = 1.0 - first - second

        here = (first >= 0) & (second >= 0) & (third >= 0)

        if not here.any():
            continue

        away = (first * depth[corner[0]] + second * depth[corner[1]]
                + third * depth[corner[2]])

        window = nearest[top:bottom, left:right]
        winner = here & (away < window)

        if not winner.any():
            continue

        window[winner] = away[winner]
        picture[top:bottom, left:right][winner] = shaded[index]


def main(args):
    where = Path(args.map) if args.map else sorted(
        (PROJECT_ROOT / "viewer" / "data").glob("*/points.f32"),
        key=lambda p: p.stat().st_mtime)[-1].parent

    started = time.monotonic()

    def say(line):
        print(f"  {line}   [{time.monotonic() - started:.0f}s]", flush=True)

    fields, points, colours, flags = load(where)
    print(f"{where.name}: {len(points):,} points")

    cloud = clean(points, colours, args.ceiling, say)
    roof = None

    if not args.ceiling:
        cloud, roof = ceiling_off(cloud, say)

    cloud = face_the_drone(cloud, fields.get("path") or [])
    say("normals      pointed back at the drone")

    mesh = surface(cloud, say)

    o3d.io.write_triangle_mesh(str(where / "mesh.ply"), mesh)
    say(f"saved        {where / 'mesh.ply'}")

    if roof:
        # The ceiling is part of the environment even when it is not drawn:
        # it is what says how tall each room is, and how low the drone's
        # headroom gets. Kept beside the mesh for the viewer to read.
        (where / "ceiling.json").write_text(json.dumps(roof))
        say(f"ceiling map  {roof['lowest']}-{roof['highest']} m, "
            f"saved {where / 'ceiling.json'}")

    out = PROJECT_ROOT / "outputs" / "viewer_check"
    out.mkdir(parents=True, exist_ok=True)

    for path in (draw(mesh, out, "A_grey_3d.png", grey=True),
                 draw(mesh, out, "B_stylized_3d.png", grey=False)):
        if path:
            print(f"  {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", help="an export folder (default: the newest)")
    parser.add_argument("--ceiling", action="store_true", help="keep the ceiling on")

    main(parser.parse_args())
