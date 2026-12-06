"""A solid house built from measured points, not from the dataset's meshes.

The Realistic 3D form has been the house's OWN furniture meshes, placed
where the scene file says. That is the simulator's answer, not anybody's
measurement, so it can say nothing about how well the flight went -- it
would look identical if the drone had never taken off.

This builds the same view out of a cloud somebody actually measured:

    --scan   the survey flight's coloured depth (points_true.npz)
    --drone  the drone's own cloud (points.f32 + colours.u8)

Both become a surface the same way. A point cloud has no inside and no
outside, so a surface cannot be fitted to it until every point knows which
way it faces; the one thing that settles that without guessing is WHERE
THE CAMERA WAS. A surface that was seen faces the thing that saw it. So
each point's normal is turned towards the nearest place the camera stood,
and Poisson then has enough to close a surface over them.

What it cannot close it does not invent: Poisson balloons a skin over
empty regions, and those vertices carry a low density, so the thinnest
few per cent are cut away again and the holes stay holes.

    python tools/cloud_mesh.py --scan ~/delta-speedtest/splat/scan-house-full \\
        --map viewer/data/102816036_truth --out web/data/house

Writes real.bin in the viewer's format: count*3 float32 places, then
count*3 uint8 colours, three corners to a triangle.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

GRID = 0.025              # metres: thin the cloud to this before fitting
NEIGHBOURS = 30           # points to look at when working out which way a bit faces
REACH = 0.12              # metres: how far to look for them
DEPTH = 10                # Poisson's octree depth -- detail against memory
THINNEST = 0.04           # share of the surface to cut as "fitted over nothing"
BUDGET = 350_000          # triangles to send to the browser
UNDER = 0.15              # keep what is this far below the ceiling


def where_it_stood(args):
    """Every place the camera was, which is what settles a normal's sign."""
    if args.scan:
        poses = np.load(Path(args.scan).expanduser() / "cameras.npz")
        key = next(k for k in ("c2w_true", "c2w_brain", "c2w", "poses") if k in poses)
        frames = poses[key]

        return np.asarray(frames)[:, :3, 3].astype(np.float64)

    fields = json.loads((Path(args.drone).expanduser() / "map.json").read_text())
    path = np.array(fields["path"], float)

    if path.shape[1] == 2:
        path = np.column_stack([path, np.full(len(path), 0.25)])

    return path[:, :3]


def measured(args):
    if args.scan:
        cloud = np.load(Path(args.scan).expanduser() / "points_true.npz")

        return cloud["xyz"].astype(np.float64), cloud["rgb"]

    folder = Path(args.drone).expanduser()
    xyz = np.frombuffer((folder / "points.f32").read_bytes(),
                        np.float32).reshape(-1, 3).astype(np.float64)
    rgb = np.frombuffer((folder / "colours.u8").read_bytes(),
                        np.uint8).reshape(-1, 3)

    return xyz, rgb[:len(xyz)]


def facing(cloud, seen_from):
    """Turn every normal towards the nearest place the camera stood."""
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=REACH, max_nn=NEIGHBOURS))

    points = np.asarray(cloud.points)
    normals = np.asarray(cloud.normals)

    _, nearest = cKDTree(seen_from).query(points, k=1)
    towards = seen_from[nearest] - points

    flip = np.einsum("ij,ij->i", normals, towards) < 0
    normals[flip] *= -1
    cloud.normals = o3d.utility.Vector3dVector(normals)

    return cloud


def write_mesh(mesh, path):
    faces = np.asarray(mesh.triangles)
    points = np.asarray(mesh.vertices)[faces].reshape(-1, 3)
    tints = (np.asarray(mesh.vertex_colors)[faces].reshape(-1, 3) * 255)

    with open(path, "wb") as handle:
        handle.write(points.astype(np.float32).tobytes())
        handle.write(tints.clip(0, 255).astype(np.uint8).tobytes())

    return len(faces)


def main(args):
    xyz, rgb = measured(args)
    seen_from = where_it_stood(args)

    print(f"{len(xyz):,} measured points, {len(seen_from):,} camera places")

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    cloud = cloud.voxel_down_sample(GRID)

    print(f"  thinned to {len(cloud.points):,} at {GRID * 100:.0f} cm")

    cloud = facing(cloud, seen_from)
    print("  normals turned towards the nearest camera")

    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=DEPTH, linear_fit=False)
    density = np.asarray(density)

    print(f"  fitted {len(mesh.triangles):,} triangles")

    mesh.remove_vertices_by_mask(density < np.quantile(density, THINNEST))

    # Poisson closes a bubble round everything, so anything outside the
    # house -- or above its ceiling -- is skin over nothing and goes.
    fields = json.loads((Path(args.map).expanduser() / "map.json").read_text())
    rooms = [r for r in fields["rooms"] if not r.get("outdoors")]
    corners = np.array([p for r in rooms for p in r["polygons"][0]], float)
    low, high = corners.min(axis=0) - 0.5, corners.max(axis=0) + 0.5
    cut = float(fields.get("ceiling_height") or 2.6) - UNDER

    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(
        [low[0], low[1], -0.3], [high[0], high[1], cut]))

    print(f"  {len(mesh.triangles):,} left after cutting the skin and the ceiling")

    if len(mesh.triangles) > BUDGET:
        mesh = mesh.simplify_quadric_decimation(BUDGET)

    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    faces = write_mesh(mesh, out / "real.bin")

    print(f"  real.bin: {faces:,} triangles, "
          f"{(out / 'real.bin').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", help="a survey flight folder")
    parser.add_argument("--drone", help="a drone map folder")
    parser.add_argument("--map", required=True, help="the map, for its bounds")
    parser.add_argument("--out", required=True, help="the web/data folder to write")
    told = parser.parse_args()

    if not told.scan and not told.drone:
        parser.error("give either --scan or --drone")

    main(told)
