"""A scan flight: the drone photographs the WHOLE house, not a stretch of it.

The first splat was built from one recorded drive, so it has the holes a
drive leaves -- a wall seen only edge-on, a corner never faced, a room the
route did not enter. No amount of cleverness fills a hole in the pictures,
so this does the only thing that can: it goes everywhere and looks at
everything.

The flight is laid out, not driven. Every spot the drone's own navmesh says
it can stand is put on a grid, and at each one it works through a list of
LOOKS: an altitude, a tilt, and how many ways to face. The list matters
more than the count. The first flight had two low altitudes and tilted only
level or down, so the ceiling, the upper half of every wall and the tops of
cupboards had no picture of them at all -- and nothing fills a hole in the
pictures. This one looks UP from below, across at head height, and steeply
DOWN from high up, which is also what gives the dollhouse view its shape.

Pictures are taken at the CAPTURE size, not the process size. The drone
processes at 960x600 because that is what a Pi 5 can do in real time, but
nothing here is processed by the drone: the pose is already known, so the
only question is how many pixels the renderer is asked for. The drone's
compute budget is not a limit on the house's reference scan.

The poses are TRUE -- this is the house as it is, the reference the drone's
own map is judged against, not a claim about what the drone could work out
for itself. The starting points come from the true depth camera for the
same reason.

    python tools/scan_flight.py --out ~/delta-speedtest/splat/scan-house

Writes, in the layout splat_train.py reads:

    record/frames/00000.npz   left_png, K        one per picture
    cameras.npz               frames, K, width, height, c2w_brain, c2w_true
    points_true.npz           xyz, rgb           the starting cloud
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SPACING = 1.5             # metres between the spots the drone hovers over
FLOOR_SLACK = 0.6         # a snapped spot this far off the floor is elsewhere
STAGE = "capture"         # the renderer's size, not the Pi's

# (altitude, tilt in degrees -- POSITIVE IS DOWN, ways to face)
LOOKS = (
    (0.55, -20.0, 6),     # low, looking up: undersides, lower walls
    (0.55,  10.0, 6),     # low, slightly down: floor and skirting
    (1.25, -25.0, 6),     # head height, up: ceiling and the top of walls
    (1.25,   0.0, 6),     # head height, level: the walk-through view
    (1.25,  25.0, 6),     # head height, down: furniture tops
    (1.95,   0.0, 6),     # high, level: across the room
    (1.95,  35.0, 6),     # high, down: the dollhouse angle
    (1.95,  60.0, 3),     # high, steeply down: straight onto the floor
)

EVERY = 10                # pixels: how finely the true depth is turned to points
GRID = 0.03               # metres: one starting point per cell
TIDY_EVERY = 150          # pictures between thinnings of the starting cloud


def spots_across(pathfinder, low, high, floor, frames):
    """Every place on the grid the drone can actually hover over."""
    import magnum as mn

    here = []
    floor_habitat = float(frames.habitat_point([0.0, 0.0, floor])[1])

    xs = np.arange(low[0], high[0] + SPACING, SPACING)
    ys = np.arange(low[1], high[1] + SPACING, SPACING)

    for x in xs:
        for y in ys:
            want = frames.habitat_point([float(x), float(y), floor])
            snapped = pathfinder.snap_point(mn.Vector3(*want))

            if any(math.isnan(float(v)) for v in snapped):
                continue

            if abs(float(snapped[1]) - floor_habitat) > FLOOR_SLACK:
                continue                       # another storey, or a stair

            slip = math.hypot(float(snapped[0]) - want[0], float(snapped[2]) - want[2])

            if slip > SPACING / 2:
                continue                       # the nearest floor is elsewhere

            here.append([float(snapped[0]), float(snapped[1]), float(snapped[2])])

    return here


def cloud_from(depth, colour, K, c2w, far=6.0):
    """The true depth of one picture as world points, every EVERY pixel."""
    rows, cols = depth.shape
    vv, uu = np.mgrid[0:rows:EVERY, 0:cols:EVERY]
    d = depth[vv, uu]
    good = np.isfinite(d) & (d > 0.25) & (d < far)

    if not good.any():
        return None, None

    camera = np.stack([(uu[good] + 0.5 - K[0, 2]) / K[0, 0] * d[good],
                       (vv[good] + 0.5 - K[1, 2]) / K[1, 1] * d[good],
                       d[good]], axis=1)

    return camera @ c2w[:3, :3].T + c2w[:3, 3], colour[vv[good], uu[good]]


def thinned(xyz, rgb):
    """One point per GRID cell. Kept small as the flight goes, because the
    whole flight's points at once would be tens of gigabytes."""
    _, keep = np.unique(np.floor(xyz / GRID).astype(np.int64), axis=0,
                        return_index=True)

    return xyz[keep], rgb[keep]


def main(args):
    out = Path(args.out).expanduser()
    # The trainer reads the pictures from `record` and, for the depth loss,
    # looks for views_full beside it -- so record sits one level down.
    record = out / "record"
    (record / "frames").mkdir(parents=True, exist_ok=True)
    (out / "views_full").mkdir(parents=True, exist_ok=True)

    fields = json.loads((Path(args.map).expanduser() / "map.json").read_text())
    rooms = [r for r in fields["rooms"] if not r.get("outdoors")]
    corners = np.array([p for r in rooms for p in r["polygons"][0]], float)
    low, high = corners.min(axis=0), corners.max(axis=0)

    from delta import frames as fr                              # noqa: E402
    from delta.sim import World                                 # noqa: E402

    world = World(stage=STAGE, true_depth=True)
    pathfinder = world.pathfinder

    if not pathfinder.is_loaded:
        raise SystemExit("No navmesh: the flight has nowhere to go.")

    left_name, _ = world.rig.stereo_pair
    K = world.rig.intrinsics(left_name, stage=STAGE)
    width, height = world.rig.resolution(STAGE)

    places = spots_across(pathfinder, low, high, float(args.floor), fr)
    per_spot = sum(ways for _, _, ways in LOOKS)
    plan = len(places) * per_spot

    print(f"{fields['name']}: {len(rooms)} rooms, "
          f"{high[0]-low[0]:.1f} x {high[1]-low[1]:.1f} m")
    print(f"{len(places)} hovering spots {SPACING} m apart, {per_spot} looks each "
          f"->  {plan} pictures at {width}x{height}", flush=True)

    if plan > args.most:
        keep = np.linspace(0, len(places) - 1, max(1, args.most // per_spot))
        places = [places[int(round(i))] for i in keep]
        print(f"thinned to {len(places)} spots ({len(places) * per_spot} "
              f"pictures) to fit --most", flush=True)

    import magnum as mn

    shot = 0
    poses = []
    batch_xyz, batch_rgb = [], []
    cloud_xyz = np.zeros((0, 3), np.float32)
    cloud_rgb = np.zeros((0, 3), np.uint8)
    started = time.time()
    total = len(places) * per_spot

    for spot in places:
        for altitude, tilt, ways in LOOKS:
            world.drone.place_at(mn.Vector3(*spot), altitude=altitude)
            world.drone.tilt(tilt - world.drone.pitch)

            for turn in range(ways):
                world.face(turn * 2 * math.pi / ways)

                seen = world.observe_rig()
                picture = seen["left"]

                np.savez_compressed(
                    record / "frames" / f"{shot:05d}.npz",
                    left_png=cv2.imencode(".png", picture)[1],
                    K=K)

                # The depth the trainer may be scored against, at the half
                # size it expects: blobs then have to sit on the surface,
                # not merely look right from where the camera stood.
                np.savez_compressed(
                    out / "views_full" / f"{shot:05d}.npz",
                    ffs=cv2.resize(seen["true_depth"], (width // 2, height // 2),
                                   interpolation=cv2.INTER_NEAREST),
                    K=K / 2.0)

                c2w = fr.world_from_optical(fr.world_from_habitat_camera(
                    seen["true_position"], seen["true_rotation"]))

                points, colour = cloud_from(seen["true_depth"], picture, K, c2w)

                if points is not None:
                    batch_xyz.append(points.astype(np.float32))
                    batch_rgb.append(colour)

                poses.append({"frame": shot, "c2w": c2w})
                shot += 1

                if shot % TIDY_EVERY == 0:
                    cloud_xyz, cloud_rgb = thinned(
                        np.concatenate([cloud_xyz] + batch_xyz),
                        np.concatenate([cloud_rgb] + batch_rgb))
                    batch_xyz, batch_rgb = [], []

                if shot % 200 == 0:
                    pace = (time.time() - started) / shot
                    left = (total - shot) * pace
                    print(f"  {shot}/{total} pictures, {pace*1000:.0f} ms each, "
                          f"{left/60:.1f} min to go, "
                          f"{len(cloud_xyz):,} starting points", flush=True)

    cloud_xyz, cloud_rgb = thinned(
        np.concatenate([cloud_xyz] + batch_xyz) if batch_xyz else cloud_xyz,
        np.concatenate([cloud_rgb] + batch_rgb) if batch_rgb else cloud_rgb)

    c2w_true = np.array([p["c2w"] for p in poses])

    np.savez(out / "cameras.npz",
             frames=np.array([p["frame"] for p in poses]),
             K=K, width=width, height=height,
             c2w_brain=c2w_true, c2w_true=c2w_true,
             record=str(record))

    np.savez(out / "points_true.npz", xyz=cloud_xyz, rgb=cloud_rgb)

    (out / "meta.json").write_text(json.dumps({
        "scene": fields.get("name"), "spots": len(places), "pictures": shot,
        "looks": [list(look) for look in LOOKS], "spacing": SPACING,
        "size": [width, height], "poses": "true",
    }, indent=1))

    eye = c2w_true[:, 2, 3]
    print(f"\n{shot} pictures in {(time.time()-started)/60:.1f} min")
    print(f"lens heights {eye.min():.2f} - {eye.max():.2f} m")
    print(f"starting cloud {len(cloud_xyz):,} points at {GRID*100:.0f} cm")
    print(f"  -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="viewer/data/102816036_truth")
    parser.add_argument("--out", default="~/delta-speedtest/splat/scan-house")
    parser.add_argument("--floor", type=float, default=0.0)
    parser.add_argument("--most", type=int, default=12000,
                        help="the most pictures to take")

    main(parser.parse_args())
