"""Depth pictures of a trained scan, from where the drone's camera stood.

For the grey 3D: the scan's own expected depth, rendered from the drone's own
camera poses (c2w_brain -- never the true ones), every --every'th picture, at
half size. Where the scan is not solid (alpha under --solid) the depth is 0,
so nothing is made up there. scan_flat.py fuses these into one surface.

The blobs are the Scan view's own .splat (splat_to_web.py's output: faint,
huge and far-off floaters already dropped), so the grey surface can only be
made of what the Scan view shows -- nothing from the training run's
leftovers outside the house. A trained run folder (point_cloud.ply) still
works, but then the floaters come too.

    python splat_depths.py SCAN.splat|SPLAT_DIR CAMERAS.npz OUT.npz [--every=2] [--solid=0.7]   (splat env)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parent))

from splat_train import DEV, render  # noqa: E402

BLOB = np.dtype([("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])


def as_t(a):
    return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=DEV)


def load_web(path):
    """The Scan view's blobs: position, size, opacity, turn. Colour is not
    needed for depth, so every blob is one flat colour."""
    b = np.fromfile(path, dtype=BLOB)
    n = len(b)
    alpha = np.clip(b["c"][:, 3].astype(np.float64) / 255.0, 1e-4, 1 - 1e-4)
    q = (b["r"].astype(np.float64) - 128) / 128
    params = {
        "means": as_t(b["p"]),
        "quats": as_t(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)),
        "scales": as_t(np.log(np.maximum(b["s"], 1e-6))),
        "opacities": as_t(np.log(alpha / (1 - alpha))),
        "sh0": as_t(np.zeros((n, 1, 3))),
        "shN": as_t(np.zeros((n, 0, 3))),
    }

    return params, 0


def load(splat_dir):
    v = PlyData.read(str(Path(splat_dir) / "point_cloud.ply"))["vertex"].data
    names = v.dtype.names
    n = len(v)
    rest = sorted((k for k in names if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1]))
    shn = np.stack([v[k] for k in rest], 1).reshape(n, 3, -1).transpose(0, 2, 1) if rest else np.zeros((n, 0, 3))
    params = {
        "means": as_t(np.stack([v["x"], v["y"], v["z"]], 1)),
        "quats": as_t(np.stack([v[f"rot_{i}"] for i in range(4)], 1)),
        "scales": as_t(np.stack([v[f"scale_{i}"] for i in range(3)], 1)),
        "opacities": as_t(v["opacity"]),
        "sh0": as_t(np.stack([v[f"f_dc_{i}"] for i in range(3)], 1)[:, None, :]),
        "shN": as_t(shn),
    }
    degree = int(round(np.sqrt(shn.shape[1] + 1))) - 1

    return params, degree


def main(source, cameras, out, every=2, solid=0.7):
    every, solid = int(every), float(solid)
    cams = np.load(cameras)
    width, height = int(cams["width"]) // 2, int(cams["height"]) // 2
    K = cams["K"].astype(np.float64).copy()
    K[:2] /= 2
    c2w = cams["c2w_brain"][::every].astype(np.float32)
    params, degree = load_web(source) if str(source).endswith(".splat") else load(source)
    depths = np.zeros((len(c2w), height, width), np.float16)
    Kt = torch.tensor(K, dtype=torch.float32, device=DEV)[None]

    with torch.no_grad():
        for start in range(0, len(c2w), 16):
            pose = torch.tensor(c2w[start:start + 16], device=DEV)
            _, alpha, info = render(params, pose, Kt, width, height, degree, depth=True)
            d = info["depth"][..., 0]
            d = torch.where(alpha[..., 0] >= solid, d, torch.zeros_like(d))
            depths[start:start + len(pose)] = d.cpu().numpy().astype(np.float16)

    # Compressed: most of a depth picture is smooth or empty.
    np.savez_compressed(out, depth=depths, c2w=c2w, K=K, width=width, height=height)
    seen = (depths > 0).mean()
    print(f"{len(c2w)} depth pictures {width}x{height} of {len(params['means']):,} blobs, from the drone's "
          f"own poses ({seen:.0%} of pixels solid) -> {out}")


if __name__ == "__main__":
    named = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    main(*[a for a in sys.argv[1:] if not a.startswith("--")], **named)
