"""A stretch of a recorded drive as a Gaussian-splat training set: every
recorded left picture, its camera pose as the BRAIN had it (its lidar SLAM's
x, y, heading; its own height estimate; the IMU's pitch and roll -- nothing
true), and the same camera's TRUE pose, kept apart for comparison only.
Starting points for the splat: the FFS depth of those pictures (views_full),
laid out with the brain's poses (and, apart, with the true ones).

    python splat_data.py RUN_DIR OUT_DIR FIRST_FRAME LAST_FRAME       (brain env)

OUT_DIR/cameras.npz   frames, K, width, height, c2w_brain, c2w_true (N x 4 x 4,
                      camera-to-world, OpenCV axes: x right, y down, z ahead)
OUT_DIR/points_brain.npz, points_true.npz   xyz (M x 3), rgb (M x 3, 0-255)
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent.parent           # simulation/, wherever the repository is
sys.path.insert(0, str(SIM))

from delta import frames as fr                                 # noqa: E402
from delta import rig as rig_module                            # noqa: E402

GROUND_LENS = 0.15            # the lenses' height over the floor, resting (the drone's radius)


def main(run_dir, out_dir, first, last):
    run, out = Path(run_dir), Path(out_dir)
    first, last = int(first), int(last)
    out.mkdir(parents=True, exist_ok=True)
    rec = run / "record"
    half = float(rig_module.load().baseline) / 2.0

    # The brain's own pose and height for every frame (its lidar SLAM log).
    brain = {}
    for line in open(next(run.glob("memory/*/*/lidar_slam.jsonl"))):
        r = json.loads(line)
        if "pose" in r and "node" not in r:
            brain[r["frame"]] = (r["pose"], r.get("alt", 0.0))
    truth = {r["frame"]: r for r in map(json.loads, open(rec / "truth.jsonl"))}

    frames, c2w_brain, c2w_true, K = [], [], [], None
    pts = {"brain": ([], []), "true": ([], [])}
    for path in sorted((rec / "frames").glob("*.npz")):
        f = int(path.stem)
        if not first <= f <= last or f not in brain or f not in truth:
            continue
        z = np.load(path)
        if "imu_pitch" not in z.files or "imu_roll" not in z.files:
            # Now and then a picture is recorded without the IMU's tilt
            # beside it (1 of 1425 in one flight): its camera pose can't be
            # known, so it is left out rather than guessed level.
            print(f"frame {f}: no IMU tilt recorded, left out", flush=True)
            continue
        K = z["K"].astype(np.float64)
        (x, y, yaw), alt = brain[f]
        # The left lens: half a baseline left of the lidar; level, then tilted by what the IMU says.
        lens = fr.from_planar(x - half * math.sin(yaw), y + half * math.cos(yaw), yaw, GROUND_LENS + float(alt or 0.0))
        tilt = np.eye(4)
        tilt[:3, :3] = fr.level_from_tilted(float(z["imu_pitch"]), float(z["imu_roll"]))
        cb = fr.world_from_optical(lens @ tilt)
        t = truth[f]
        ct = fr.world_from_optical(fr.world_from_habitat_camera(t["lens"], t["rotation"]))
        frames.append(f)
        c2w_brain.append(cb)
        c2w_true.append(ct)

        # Starting points: FFS depth (halved), every 4th pixel, 0.2-4 m.
        view = run / "views_full" / f"{f:05d}.npz"
        if view.exists():
            v = np.load(view)
            depth, Kh = v["ffs"].astype(np.float32), v["K"].astype(np.float64)
            rgb = cv2.imdecode(z["left_png"], cv2.IMREAD_COLOR)
            rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
            vv, uu = np.mgrid[0:depth.shape[0]:4, 0:depth.shape[1]:4]
            d = depth[vv, uu]
            ok = np.isfinite(d) & (d > 0.2) & (d < 4.0)
            cam = np.stack([(uu[ok] + 0.5 - Kh[0, 2]) / Kh[0, 0] * d[ok], (vv[ok] + 0.5 - Kh[1, 2]) / Kh[1, 1] * d[ok],
                            d[ok]], axis=1)
            for name, c2w in (("brain", cb), ("true", ct)):
                pts[name][0].append(cam @ c2w[:3, :3].T + c2w[:3, 3])
                pts[name][1].append(rgb[vv[ok], uu[ok]])

    sample = cv2.imdecode(np.load(rec / "frames" / f"{frames[0]:05d}.npz")["left_png"], cv2.IMREAD_COLOR)
    np.savez(out / "cameras.npz", frames=np.array(frames), K=K, width=sample.shape[1], height=sample.shape[0],
             c2w_brain=np.array(c2w_brain), c2w_true=np.array(c2w_true), record=str(rec))
    for name, (xyz, rgb) in pts.items():
        xyz, rgb = np.concatenate(xyz), np.concatenate(rgb)
        # One point per 2 cm cell.
        _, keep = np.unique(np.floor(xyz / 0.02).astype(np.int64), axis=0, return_index=True)
        np.savez(out / f"points_{name}.npz", xyz=xyz[keep].astype(np.float32), rgb=rgb[keep])
        print(f"points with the {name} poses: {len(keep)}")

    a = np.array(c2w_brain)[:, :3, 3]
    b = np.array(c2w_true)[:, :3, 3]
    # The brain's world is its own -- a different origin AND a different
    # north, since its map starts facing wherever the drone was switched
    # on. Lined up with the truth's here, once, turn and shift together
    # (Kabsch), only to say how far apart they are. A shift alone leaves
    # the turn in the answer and reports metres where there are
    # centimetres.
    am, bm = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - am).T @ (b - bm))
    turn = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    off = np.linalg.norm((a - am) @ turn.T + bm - b, axis=1)
    print(f"{len(frames)} pictures, frames {frames[0]}-{frames[-1]}, {sample.shape[1]}x{sample.shape[0]}; "
          f"brain camera vs true (after lining the two worlds up): "
          f"median {np.median(off) * 100:.1f} cm, max {off.max() * 100:.1f} cm")
    (out / "meta.json").write_text(json.dumps({"run": str(run), "first": first, "last": last, "pictures": len(frames)},
                                              indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
