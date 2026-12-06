"""A recorded flight's views again, at the cameras' full processing size
(the recorder keeps halved pictures, and stereo on halved pictures has half
the disparity): the stereo pair rendered where each recorded picture was
taken, and the depth matched from that pair -- the drone's own two lenses,
nothing more. Stored halved, for splat_data.py.

Depth from Fast-FoundationStereo (the `ffs` env and its weights, see
where.py) when this computer has it, else OpenCV's semi-global matching
(SGBM, the brain's own classic stereo, delta/brain/depth.py): no GPU, no
download, rougher in 3D (67% of surfaces in place against 82%), the 2D map
about the same (0.91 against 0.92).

    python render_views.py RUN_DIR      (habitat env)
writes RUN_DIR/views_full/NNNNN.npz: ffs (the matched depth, float16), K
(VIEWS_TRUE=1 adds Habitat's true depth beside it, for the examiner only)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import magnum as mn
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from where import SIM, has_ffs                                 # noqa: E402

sys.path.insert(0, str(SIM))
from delta.sim import SENSORS, World                           # noqa: E402


def render(world, position, q):
    """The rig's left and right pictures, the left's true depth, K and the
    left lens's position, with the sensor head at `position` turned by `q`."""
    node = world.simulator.agents[SENSORS].scene_node
    node.translation = mn.Vector3(*position)
    node.rotation = q
    obs = world.simulator.get_sensor_observations(agent_ids=[SENSORS])
    obs = obs[SENSORS] if SENSORS in obs else obs
    left, right = world.rig.stereo_pair
    lens = world.simulator.agents[SENSORS].get_state().sensor_states[world.rig.rgb_uuid(left)]
    rgb = np.ascontiguousarray(obs[world.rig.rgb_uuid(left)][..., :3])
    rgb_right = np.ascontiguousarray(obs[world.rig.rgb_uuid(right)][..., :3])
    depth = np.squeeze(obs[world.rig.depth_uuid(left)]).astype(np.float32)
    h, w = depth.shape
    f = (w / 2.0) / math.tan(math.radians(world.rig.camera(left).hfov) / 2.0)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    return rgb, rgb_right, depth, K, [float(v) for v in lens.position]


class Sgbm:
    """OpenCV semi-global matching, as the brain's SGBMDepth does it (full
    resolution, holes left as holes)."""

    def __init__(self, fx, baseline, nearest=0.3, block=5):
        self.fx, self.baseline = fx, baseline
        disparities = int(16 * np.ceil(min(256.0, fx * baseline / nearest) / 16))
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=disparities, blockSize=block, P1=8 * block * block,
            P2=32 * block * block, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
            speckleRange=2, preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def ask(self, pair):
        left, right = (cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in pair)
        d = self.matcher.compute(left, right).astype(np.float32) / 16.0
        self._depth = np.where(d > 0.5, self.fx * self.baseline / np.maximum(d, 1e-6), 0.0).astype(np.float32)

    def answer(self):
        return (self._depth,)

    def close(self):
        pass


def main(run_dir):
    run = Path(run_dir)
    rec = run / "record"
    out = run / "views_full"
    out.mkdir(exist_ok=True)
    meta = json.loads((rec / "meta.json").read_text())
    # Where each recorded picture was taken (the recorder's note of it).
    truth = {r["frame"]: r for r in map(json.loads, open(rec / "truth.jsonl"))}
    frames = sorted(int(p.stem) for p in (rec / "frames").glob("*.npz"))
    todo = [f for f in frames if not (out / f"{f:05d}.npz").exists()]

    world = World(stage="process", true_depth=True)
    # Where the left lens sits on the sensor head: rendered once from the origin.
    *_, lens0 = render(world, (0.0, 0.0, 0.0), mn.Quaternion())
    offset = mn.Vector3(*lens0)

    def at(f):
        t = truth[f]
        w, x, y, z = t["rotation"]
        q = mn.Quaternion(mn.Vector3(x, y, z), w)
        head = mn.Vector3(*t["lens"]) - q.transform_vector(offset)
        return render(world, tuple(head), q)

    rgb, _, _, K, lens = at(frames[0])
    err = float(np.linalg.norm(np.array(lens) - np.array(truth[frames[0]]["lens"])))
    assert err < 0.002, f"re-rendered lens {err * 100:.1f} cm from the recorded one"
    size = (rgb.shape[1], rgb.shape[0])
    half = (size[0] // 2, size[1] // 2)
    Kh = K.copy()
    Kh[:2] *= 0.5

    if has_ffs() and os.environ.get("DEPTH", "") != "sgbm":
        from helpers import Helper

        matcher, name = Helper("ffs", "ffs", "serve_ffs.py", [float(K[0, 0]), meta["baseline"]], run), "FFS"
    else:
        matcher, name = Sgbm(float(K[0, 0]), float(meta["baseline"])), "OpenCV SGBM (no ffs env on this computer)"
    print(f"{len(todo)} views to render at {size}, depth by {name}", flush=True)

    started = time.time()
    # GPU_DUTY: the share of the time this works; the rest it sleeps, frame by
    # frame, so the GPU is left that much free.
    duty = float(os.environ.get("GPU_DUTY", "0.7"))
    # VIEWS_TRUE=0 (the scans): keep the drone's own depth only, compressed.
    keep_true = os.environ.get("VIEWS_TRUE", "1") == "1"
    for n, f in enumerate(todo):
        began = time.time()
        rgb, right, depth, _, _ = at(f)
        matcher.ask([rgb, right])
        (d,) = matcher.answer()
        d = cv2.resize(d, size, interpolation=cv2.INTER_NEAREST)
        ffs_half = cv2.resize(d, half, interpolation=cv2.INTER_NEAREST).astype(np.float16)
        if keep_true:
            np.savez(out / f"{f:05d}.npz", ffs=ffs_half,
                     depth=cv2.resize(depth, half, interpolation=cv2.INTER_NEAREST).astype(np.float16),
                     K=Kh.astype(np.float32))
        else:
            np.savez_compressed(out / f"{f:05d}.npz", ffs=ffs_half, K=Kh.astype(np.float32))
        if n % 100 == 0:
            print(f"  {n}/{len(todo)}  {time.time() - started:.0f} s", flush=True)
        if duty < 1.0 and name == "FFS":
            time.sleep((time.time() - began) * (1.0 / duty - 1.0))
    matcher.close()
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
