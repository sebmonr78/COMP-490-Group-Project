"""A trained splat (point_cloud.ply) as the compact .splat file web viewers
load: 32 bytes a blob -- position, size, colour with opacity, rotation --
the most visible blobs first. Faint blobs (opacity under --min_opacity) are
left out; --top cuts everything above that height (metres over the floor),
for a view from above with the ceiling off. Clean-up, from the drone's own
data only: --cameras (a splat_data.py cameras.npz) with --near drops blobs
further than that (metres) from anywhere the drone's camera was -- what it
saw only far off, through doorways, is what floats; --maxsize drops blobs
bigger than that (metres).

    python splat_to_web.py SPLAT_DIR OUT.splat [--min_opacity=0.1] [--top=]
        [--cameras=DATA/cameras.npz --near=4] [--maxsize=0.3]                 (splat env)
"""
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

SH_C0 = 0.28209479177387814


def main(splat_dir, out, min_opacity=0.1, top=None, cameras=None, near=None, maxsize=None):
    v = PlyData.read(str(Path(splat_dir) / "point_cloud.ply"))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1)).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"]))
    rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    keep = opacity >= float(min_opacity)
    if top not in (None, ""):
        keep &= xyz[:, 2] <= float(top)
    if cameras and near:
        from scipy.spatial import cKDTree
        centres = np.load(cameras)["c2w_brain"][:, :3, 3]
        keep &= cKDTree(centres).query(xyz)[0] <= float(near)
    if maxsize:
        keep &= scale.max(axis=1) <= float(maxsize)
    order = np.argsort(-(scale.prod(axis=1) * opacity)[keep])
    idx = np.nonzero(keep)[0][order]
    rows = np.zeros(len(idx), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    rows["p"], rows["s"] = xyz[idx], scale[idx]
    rows["c"][:, :3] = np.clip(rgb[idx] * 255, 0, 255).astype(np.uint8)
    rows["c"][:, 3] = np.clip(opacity[idx] * 255, 0, 255).astype(np.uint8)
    rows["r"] = np.clip(q[idx] * 128 + 128, 0, 255).astype(np.uint8)
    rows.tofile(out)
    lo, hi = np.percentile(xyz[idx], 2, axis=0), np.percentile(xyz[idx], 98, axis=0)
    print(f"{len(idx)} blobs -> {out} ({Path(out).stat().st_size / 1e6:.1f} MB); "
          f"middle {np.round((lo + hi) / 2, 2).tolist()}, extent {np.round(hi - lo, 2).tolist()}")


if __name__ == "__main__":
    named = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    main(*[a for a in sys.argv[1:] if not a.startswith("--")], **named)
