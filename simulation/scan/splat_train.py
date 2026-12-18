"""A Gaussian splat of a recorded stretch of a drive (splat_data.py's), with
gsplat: trained on the left pictures from the poses the brain had for them
(or, for comparison only, the true ones), every 8th picture held out to judge
it by. The poses can be fine-tuned as it trains (a few cm and a fraction of a
degree a camera, as structure-from-motion apps do after the fact).

    python splat_train.py DATA_DIR OUT_DIR [--poses=brain|true] [--steps=7000]
        [--refine=1] [--duty=0.55] [--holdout=8]                        (splat env)

OUT_DIR/point_cloud.ply   the splat (the usual 3DGS layout: SuperSplat and
                          other viewers open it)
OUT_DIR/metrics.json      held-out pictures: PSNR and SSIM of the splat's view
                          against the real picture, from the pose as given and
                          after lining that one camera up
OUT_DIR/compare/*.jpg     held-out: real | splat
OUT_DIR/dollhouse.jpg     from above, ceiling off
OUT_DIR/new_views.gif     a path the drone never took (30 cm right, 40 cm up)
--duty: the share of the time it works; it sleeps the rest, so the GPU is
not taken over.
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

DEV = "cuda"
SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------

def ssim(a, b):
    """SSIM of two images (1 x 3 x H x W, 0-1), an 11-pixel Gaussian window."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    w = g.expand(3, 1, 11, 11)
    mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    s_aa = F.conv2d(a * a, w, padding=5, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, padding=5, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))).mean()


def psnr(a, b):
    return float(-10.0 * torch.log10(F.mse_loss(a, b)))


def axis_angle(w):
    """Rotation matrices (N x 3 x 3) from axis-angle vectors (N x 3)."""
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    k = w / theta
    K = torch.zeros(w.shape[0], 3, 3, device=w.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return torch.eye(3, device=w.device)[None] + s * K + (1 - c) * (K @ K)


def corrected(c2w, delta):
    """Camera-to-world poses with a small correction in the camera's own frame."""
    T = torch.eye(4, device=c2w.device).repeat(len(delta), 1, 1)
    T[:, :3, :3] = axis_angle(delta[:, 3:])
    T[:, :3, 3] = delta[:, :3]
    return c2w @ T


def render(params, c2w, K, width, height, sh_degree, background=None, depth=False):
    """The splat's picture from `c2w` (and, with `depth`, its expected depth
    as a 4th channel)."""
    viewmats = torch.linalg.inv(c2w)
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    image, alpha, info = rasterization(
        params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
        torch.sigmoid(params["opacities"]), colors, viewmats, K.expand(len(c2w), 3, 3), width, height,
        sh_degree=sh_degree, packed=False, near_plane=0.02, far_plane=50.0,
        render_mode="RGB+ED" if depth else "RGB")
    if depth:
        info["depth"] = image[..., 3:4]
        image = image[..., :3]
    if background is not None:
        image = image + (1.0 - alpha) * background
    return image.clamp(0, 1), alpha, info


def save_ply(params, path):
    """The usual 3DGS .ply: position, normal (0), colour (SH), opacity, scale, rotation."""
    p = {k: v.detach().cpu().numpy() for k, v in params.items()}
    n = len(p["means"])
    dc = p["sh0"].reshape(n, 3)
    rest = p["shN"].transpose(0, 2, 1).reshape(n, -1)
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] +
             [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"] +
             [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.concatenate([p["means"], np.zeros((n, 3)), dc, rest, p["opacities"][:, None], p["scales"], p["quats"]],
                          axis=1).astype(np.float32)
    rows = np.empty(n, dtype=[(name, "f4") for name in names])
    for i, name in enumerate(names):
        rows[name] = data[:, i]
    PlyData([PlyElement.describe(rows, "vertex")]).write(str(path))


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Camera-to-world (OpenCV axes) at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, eye
    return m


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def main(data_dir, out_dir, poses="brain", steps=7000, refine=1, duty=0.55, holdout=8, depth=0.0, maxsize=None, wide=0):
    """depth: weight of the depth loss -- the splat's depth against the
    drone's own FFS depth of the same picture (0: pictures only, as a video
    app does). Blobs then sit on surfaces, not anywhere that only looks
    right from where the camera was."""
    data, out = Path(data_dir), Path(out_dir)
    steps, refine, duty, holdout, depth = int(steps), int(refine), float(duty), int(holdout), float(depth)
    (out / "compare").mkdir(parents=True, exist_ok=True)
    cams = np.load(data / "cameras.npz")
    record = Path(str(cams["record"]))
    width, height = int(cams["width"]), int(cams["height"])
    # wide: train on smaller copies than were shot. The flight keeps the
    # best pictures it took; the training uses what the card can hold.
    scale = (float(int(wide)) / width) if int(wide) else 1.0
    Kn = np.array(cams["K"], dtype=np.float32)
    if scale != 1.0:
        width, height = int(round(width * scale)), int(round(height * scale))
        Kn[:2] *= scale
    K = torch.tensor(Kn, dtype=torch.float32, device=DEV)
    c2w_all = torch.tensor(cams[f"c2w_{poses}"], dtype=torch.float32, device=DEV)
    frames = cams["frames"]

    # The pictures, as recorded (the recorder's PNG holds them in RGB order).
    # They live in a file on the disk, not on the card: a few thousand of
    # them is tens of gigabytes, and a step uses one. Decoded once, then
    # read straight off the disk for the rest of the run.
    n = len(frames)
    album = data / f"pictures_{width}x{height}.u8"
    shape = (n, height, width, 3)

    if not album.exists() or album.stat().st_size != n * height * width * 3:
        print(f"decoding {n} pictures into {album.name} ...", flush=True)
        store = np.memmap(album, np.uint8, "w+", shape=shape)
        for k, f in enumerate(frames):
            z = np.load(record / "frames" / f"{f:05d}.npz")
            pic = cv2.imdecode(z["left_png"], cv2.IMREAD_COLOR)
            if pic.shape[:2] != (height, width):
                pic = cv2.resize(pic, (width, height), interpolation=cv2.INTER_AREA)
            store[k] = pic
        store.flush()
        del store

    images = np.memmap(album, np.uint8, "r", shape=shape)

    def look(i):
        """One picture, on the card, 0-1."""
        return torch.from_numpy(np.asarray(images[i])).to(DEV)[None].float() / 255.0

    # The drone's own depth for each picture (FFS, halved), 0.2-5 m; 0 where none.
    depths = None
    dh, dw = height // 2, width // 2

    if depth > 0:
        run = record.parent
        ruler = data / f"depths_{dw}x{dh}.f16"

        if not ruler.exists() or ruler.stat().st_size != n * dh * dw * 2:
            print(f"reading {n} depth views into {ruler.name} ...", flush=True)
            store = np.memmap(ruler, np.float16, "w+", shape=(n, dh, dw))
            for k, f in enumerate(frames):
                v = run / "views_full" / f"{f:05d}.npz"
                d = np.load(v)["ffs"].astype(np.float32) if v.exists() else np.zeros((dh, dw), np.float32)
                d[~np.isfinite(d) | (d < 0.2) | (d > 5.0)] = 0.0
                if d.shape != (dh, dw):
                    d = cv2.resize(d, (dw, dh), interpolation=cv2.INTER_NEAREST)
                store[k] = d
            store.flush()
            del store

        depths = np.memmap(ruler, np.float16, "r", shape=(n, dh, dw))

    def depth_of(i):
        return torch.from_numpy(np.asarray(depths[i])).to(DEV)[None, ..., None].float()
    test = np.arange(n)[np.arange(n) % holdout == holdout // 2]
    train = np.setdiff1d(np.arange(n), test)
    print(f"{n} pictures ({len(train)} to train on, {len(test)} held out), {width}x{height}, poses: {poses}",
          flush=True)

    # Starting blobs: the depth points, sized by their neighbours.
    pts = np.load(data / f"points_{poses}.npz")
    xyz, rgb = pts["xyz"], pts["rgb"].astype(np.float32) / 255.0
    if len(xyz) > 400_000:
        pick = np.random.default_rng(0).choice(len(xyz), 400_000, replace=False)
        xyz, rgb = xyz[pick], rgb[pick]
    d, _ = cKDTree(xyz).query(xyz, k=4)
    size = np.clip(d[:, 1:].mean(axis=1), 0.003, 0.2)
    centres = c2w_all[:, :3, 3].cpu().numpy()
    scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) * 1.1 + 1.0
    m = len(xyz)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(xyz, device=DEV)),
        "scales": torch.nn.Parameter(torch.tensor(np.log(size)[:, None].repeat(3, 1), dtype=torch.float32, device=DEV)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEV).repeat(m, 1)),
        "opacities": torch.nn.Parameter(torch.full((m,), math.log(0.1 / 0.9), device=DEV)),
        "sh0": torch.nn.Parameter(torch.tensor((rgb - 0.5) / SH_C0, dtype=torch.float32, device=DEV)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(m, 15, 3, device=DEV)),
    })
    rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
             "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in rates.items()}
    means_decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / steps))
    # maxsize: metres; a blob grown bigger is dropped (by default up to a tenth of the scene, ~0.8 m here).
    strategy = DefaultStrategy(refine_stop_iter=int(steps * 0.7), reset_every=3000, verbose=False,
                               prune_scale3d=0.1 if maxsize is None else float(maxsize) / scene_scale)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    # The poses' own fine-tuning: a small move and turn per camera.
    delta = torch.nn.Parameter(torch.zeros(n, 6, device=DEV))
    pose_opt = torch.optim.Adam([delta], lr=2e-5)

    started, busy = time.time(), 0.0
    for step in range(steps):
        began = time.time()
        i = int(np.random.default_rng(step).choice(train))
        c2w = corrected(c2w_all[i:i + 1], delta[i:i + 1]) if refine and step >= 500 else c2w_all[i:i + 1]
        sh_degree = min(3, step // 1000)
        image, alpha, info = render(params, c2w, K, width, height, sh_degree, depth=depth > 0)
        target = look(i)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = 0.8 * F.l1_loss(image, target) + 0.2 * (1.0 - ssim(image.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)))
        if depths is not None:
            # The splat's depth, halved to the FFS depth's size, against it where FFS has an answer.
            rendered = F.avg_pool2d(info["depth"].permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            measured = depth_of(i)
            has = measured > 0
            if has.any():
                loss = loss + depth * F.l1_loss(rendered[has], measured[has])
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_decay.step()
        if refine and step >= 500:
            pose_opt.step()
        pose_opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        spent = time.time() - began
        busy += spent
        if duty < 1.0:
            time.sleep(spent * (1.0 / duty - 1.0))
        if step % 500 == 0 or step == steps - 1:
            print(f"  step {step:5d}  loss {loss.item():.4f}  blobs {len(params['means']):8d}  "
                  f"{time.time() - started:5.0f} s", flush=True)

    # ---------------------------------------------------------------
    # Judged on the held-out pictures
    # ---------------------------------------------------------------
    for p in params.values():
        p.requires_grad_(False)
    as_given, lined_up = [], []
    for k, i in enumerate(test):
        target = look(i)
        with torch.no_grad():
            image, _, _ = render(params, c2w_all[i:i + 1], K, width, height, 3)
        as_given.append((psnr(image, target), float(ssim(image.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)))))
        # That one camera lined up with the splat (as is usual when poses were tuned): 150 small steps.
        d = torch.nn.Parameter(torch.zeros(1, 6, device=DEV))
        o = torch.optim.Adam([d], lr=1e-3)
        for _ in range(150):
            img, _, _ = render(params, corrected(c2w_all[i:i + 1], d), K, width, height, 3)
            l = F.l1_loss(img, target)
            o.zero_grad()
            l.backward()
            o.step()
        with torch.no_grad():
            image, _, _ = render(params, corrected(c2w_all[i:i + 1], d), K, width, height, 3)
        lined_up.append((psnr(image, target), float(ssim(image.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)))))
        both = np.concatenate([target[0].cpu().numpy(), image[0].cpu().numpy()], axis=1)
        cv2.imwrite(str(out / "compare" / f"{k:02d}_frame{frames[i]:05d}.jpg"),
                    cv2.cvtColor((both * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    a, b = np.array(as_given), np.array(lined_up)
    metrics = {"poses": poses, "refine": refine, "depth": depth, "steps": steps, "pictures": n, "held_out": len(test),
               "blobs": int(len(params["means"])), "train_s": round(busy, 1), "wall_s": round(time.time() - started, 1),
               "held_out_psnr_as_given": round(float(a[:, 0].mean()), 2),
               "held_out_ssim_as_given": round(float(a[:, 1].mean()), 3),
               "held_out_psnr_lined_up": round(float(b[:, 0].mean()), 2),
               "held_out_ssim_lined_up": round(float(b[:, 1].mean()), 3)}
    if refine:
        moved = delta.detach()
        metrics["pose_tuning_cm_median"] = round(float(moved[:, :3].norm(dim=1).median()) * 100, 2)
        metrics["pose_tuning_deg_median"] = round(math.degrees(float(moved[:, 3:].norm(dim=1).median())), 3)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics), flush=True)
    save_ply(params, out / "point_cloud.ply")

    # ---------------------------------------------------------------
    # Pictures for people: from above with the ceiling off; a new path
    # ---------------------------------------------------------------
    with torch.no_grad():
        keep = (torch.sigmoid(params["opacities"]) > 0.05) & (params["means"][:, 2] < 2.1)
        low = {k: v[keep] for k, v in params.items()}
        floor_pts = low["means"][:, :2].cpu().numpy()
        lo, hi = np.percentile(floor_pts, 2, axis=0), np.percentile(floor_pts, 98, axis=0)
        centre = (lo + hi) / 2.0
        span = float(max(hi - lo)) + 1.0
        Kd = torch.tensor([[700.0, 0, 640], [0, 700.0, 400], [0, 0, 1]], device=DEV)
        eye = [centre[0] - 0.35 * span, centre[1] - 0.35 * span, 0.9 * span]
        view = torch.tensor(look_at(eye, [centre[0], centre[1], 0.0]), dtype=torch.float32, device=DEV)[None]
        image, _, _ = render(low, view, Kd, 1280, 800, 3, background=torch.ones(3, device=DEV))
        cv2.imwrite(str(out / "dollhouse.jpg"), cv2.cvtColor((image[0].cpu().numpy() * 255).astype(np.uint8),
                                                             cv2.COLOR_RGB2BGR))
        shots = []
        for i in train[::max(1, len(train) // 60)]:
            c2w = c2w_all[i].clone()
            c2w[:3, 3] += c2w[:3, 0] * 0.3                 # 30 cm to the camera's right
            c2w[2, 3] += 0.4                               # 40 cm up
            image, _, _ = render(params, c2w[None], K, width, height, 3)
            shots.append(cv2.resize((image[0].cpu().numpy() * 255).astype(np.uint8), (width // 2, height // 2)))
        imageio.mimsave(out / "new_views.gif", shots, duration=0.12, loop=0)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    named = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    main(*[a for a in sys.argv[1:] if not a.startswith("--")], **named)
