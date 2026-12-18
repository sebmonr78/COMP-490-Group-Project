"""Every picture the drone took, with where it stood when it took it.

The maps show what was worked out. This shows what it was worked out FROM.
Click a spot and you get the photograph the camera actually had of it --
which is the honest answer to "why is this bit of the scan bad", because
usually the answer is that the only look at it was from eight metres away,
side on, or that there never was one.

Poses that came from the drone's own reckoning are moved into the house's
frame first, by the one rigid motion that best takes its cameras onto the
true ones. That is a change of coordinates, not a correction: the pictures
still sit where the DRONE believed it was standing, which is the whole
point -- its map and its pictures agree with each other, and both can be
compared with the house.

    python tools/views_export.py --cameras ~/delta-speedtest/splat/scan-house-full/cameras.npz \\
        --out web/data/house --poses true

Writes views.json (the poses) and views/00000.jpg (the pictures).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from splat_align import rigid  # noqa: E402


def main(args):
    out = Path(args.out)
    shed = out / "views"
    shed.mkdir(parents=True, exist_ok=True)

    for old in shed.glob("*.jpg"):
        old.unlink()

    said = Path(args.cameras).expanduser().resolve()
    cameras = np.load(said)
    frames = cameras["frames"]

    # A run may store where its pictures are relative to itself, or
    # relative to the folder the whole batch was run from, so the stored
    # path is tried against both rather than assumed to be either.
    told = Path(str(cameras["record"]))
    record = None

    for guess in (told, said.parent / told, said.parent.parent / told):
        if (guess / "frames").is_dir():
            record = guess.resolve()
            break

    if record is None:
        raise SystemExit(f"no pictures for {said}: tried {told} "
                         f"from {said.parent} and {said.parent.parent}")

    c2w = np.array(cameras[f"c2w_{args.poses}"], float)

    moved = ""

    if args.poses == "brain":
        here = np.array(cameras["c2w_brain"], float)[:, :3, 3]
        there = np.array(cameras["c2w_true"], float)[:, :3, 3]
        turn, shift = rigid(here, there)
        c2w = c2w.copy()
        c2w[:, :3, :3] = turn @ c2w[:, :3, :3]
        c2w[:, :3, 3] = c2w[:, :3, 3] @ turn.T + shift
        angle = np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))
        moved = f", turned {angle:.1f} deg into the house's frame"

    keep = list(range(0, len(frames), max(1, args.every)))
    print(f"{len(frames):,} pictures, keeping {len(keep):,}{moved}", flush=True)

    eyes, looks, kept = [], [], []

    for n, i in enumerate(keep):
        picture = record / "frames" / f"{int(frames[i]):05d}.npz"

        if not picture.exists():
            continue

        raw = cv2.imdecode(np.load(picture)["left_png"], cv2.IMREAD_COLOR)
        tall = int(round(raw.shape[0] * args.wide / raw.shape[1]))
        small = cv2.resize(raw, (args.wide, tall), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(shed / f"{len(kept):05d}.jpg"), small,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality])

        # The optical frame looks down its own +z.
        eyes.append(c2w[i, :3, 3])
        looks.append(c2w[i, :3, 2])
        kept.append(int(frames[i]))

        if len(kept) % 500 == 0:
            print(f"  {len(kept):,} written", flush=True)

    eyes = np.array(eyes)
    looks = np.array(looks)
    looks /= np.maximum(np.linalg.norm(looks, axis=1, keepdims=True), 1e-9)

    (out / "views.json").write_text(json.dumps({
        "count": len(kept),
        "size": [args.wide, tall],
        "poses": args.poses,
        "eye": np.round(eyes, 3).ravel().tolist(),
        "look": np.round(looks, 4).ravel().tolist(),
        "frame": kept,
    }))

    size = sum(p.stat().st_size for p in shed.glob("*.jpg"))
    print(f"{len(kept):,} views -> {out/'views.json'} and {shed}")
    print(f"  lens heights {eyes[:,2].min():.2f} - {eyes[:,2].max():.2f} m, "
          f"pictures {size/1e6:.0f} MB at {args.wide}px")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--poses", default="true", choices=("true", "brain"))
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--wide", type=int, default=320)
    parser.add_argument("--quality", type=int, default=78)

    main(parser.parse_args())
