"""Build the room surface from saved views, with a depth of your choosing.

The mesh the drone's own run produced came out crumpled, and the reason was
measured, not guessed: in that cloud a wall is 27 cm thick. Depth Anything
is not metric, so every view puts the same wall at a slightly different
distance, and no surface fitter can make one clean wall out of a 27 cm fog.

The bench already collected the same house with three depths side by side
(~/delta-speedtest/views-*), so this lifts those views into one cloud and
runs the same cleaning, ceiling cut and surface fit as tools/mesh_build.py.
Choose the depth and compare:

    da3    what the brain uses live   (monocular, scaled off the floor)
    ffs    real stereo, offline grade
    true   the simulator's own depth  -- examiner's copy, never a product

The poses stored with these views are the true ones, so this isolates ONE
thing: how much of the mess is the depth. It is a diagnosis, not the user's
map; the real map is built on the drone's own poses.

    python tools/mesh_from_views.py ~/delta-speedtest/views-102816036 --depth ffs
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mesh_build  # noqa: E402

NEAR, FAR = 0.25, 5.5     # metres: trust the depth only in this band


def lift(path, kind, every, stride, say):
    """Every view's depth as world points, in the map's frame."""
    files = sorted(Path(path).glob("*.npz"))[::every]

    if not files:
        raise SystemExit(f"No views in {path}")

    clouds, camera = [], []

    for file in files:
        view = np.load(file)

        if kind not in view.files:
            raise SystemExit(f"{file.name} has no '{kind}' depth")

        depth = view[kind].astype(np.float32)[::stride, ::stride]
        K, R, lens = view["K"], view["R"], view["lens"]

        if kind == "da3":
            scale = float(view["da3_floor_scale"])
            depth = depth * (scale if np.isfinite(scale) else 1.0)

        rows, cols = depth.shape
        v, u = np.mgrid[0:rows, 0:cols].astype(np.float32) * stride

        # A pixel's ray, in the camera's own frame: looking down -z.
        rays = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0],
                         -(v + 0.5 - K[1, 2]) / K[1, 1],
                         -np.ones_like(u)], axis=-1)

        good = np.isfinite(depth) & (depth > NEAR) & (depth < FAR)

        if not good.any():
            continue

        here = lens + (rays[good] * depth[good][:, None]) @ R.T
        clouds.append(here.astype(np.float32))
        camera.append(lens)

    points = np.concatenate(clouds)
    camera = np.array(camera)

    # Habitat stands y up with the floor across x and z; the map lies flat,
    # x across, y along, z the height above the floor.
    floor = np.percentile(points[:, 1], 0.5)

    world = np.stack([points[:, 0], -points[:, 2], points[:, 1] - floor], axis=1)
    path_xy = np.stack([camera[:, 0], -camera[:, 2], camera[:, 1] - floor], axis=1)

    say(f"lifted       {len(files)} views, {len(world):,} points ({kind})")

    return world, path_xy


def thickness(points, say):
    """How thick a surface is, measured where surfaces are vertical.

    A clean wall is a few centimetres thick. This takes vertical slabs of
    points and measures how far they scatter across their own plane, which
    is the number that decides whether a surface fit can work at all.
    """
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud = cloud.voxel_down_sample(0.03)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.25, max_nn=30))

    place = np.asarray(cloud.points)
    normal = np.asarray(cloud.normals)

    upright = (np.abs(normal[:, 2]) < 0.3) & (place[:, 2] > 0.6) & (place[:, 2] < 1.8)

    if upright.sum() < 500:
        return None

    tree = o3d.geometry.KDTreeFlann(cloud)
    spreads = []

    for i in np.random.default_rng(0).choice(np.flatnonzero(upright), 400, replace=False):
        _, near, _ = tree.search_radius_vector_3d(place[i], 0.30)

        if len(near) < 20:
            continue

        across = (place[near] - place[i]) @ normal[i]
        spreads.append(np.percentile(across, 84) - np.percentile(across, 16))

    if not spreads:
        return None

    say(f"thickness    {np.median(spreads) * 100:.1f} cm across a wall "
        f"(a real wall face is under ~4 cm)")

    return float(np.median(spreads))


def main(args):
    started = time.monotonic()

    def say(line):
        print(f"  {line}   [{time.monotonic() - started:.0f}s]", flush=True)

    print(f"{Path(args.views).name}: {args.depth} depth")

    points, path = lift(args.views, args.depth, args.every, args.stride, say)
    thickness(points, say)

    grey = np.full((len(points), 3), 180, np.uint8)
    cloud = mesh_build.clean(points, grey, False, say)

    if not args.ceiling:
        cloud, roof = mesh_build.ceiling_off(cloud, say)

    cloud = mesh_build.face_the_drone(cloud, path.tolist())
    say("normals      pointed back at the camera")

    mesh = mesh_build.surface(cloud, say)

    out = PROJECT_ROOT / "outputs" / "viewer_check"
    out.mkdir(parents=True, exist_ok=True)

    o3d.io.write_triangle_mesh(str(out / f"mesh_{args.depth}.ply"), mesh)

    for tilt, tag in ((0.95, "high"), (0.35, "low")):
        drawn = mesh_build.draw(mesh, out, f"D_{args.depth}_{tag}.png",
                                grey=True, yaw=args.yaw, tilt=tilt)

        if drawn:
            print(f"  {drawn}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", help="a collected views folder")
    parser.add_argument("--depth", default="ffs", choices=("ffs", "da3", "true"))
    parser.add_argument("--every", type=int, default=3, help="use every Nth view")
    parser.add_argument("--stride", type=int, default=3, help="use every Nth pixel")
    parser.add_argument("--yaw", type=float, default=0.6)
    parser.add_argument("--ceiling", action="store_true", help="keep the ceiling on")

    main(parser.parse_args())
