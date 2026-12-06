"""The things in the drone's pictures, as 3D points -- for scan_flat.py to
gather into objects.

Every picture the grey 3D's depth was rendered for (every other one the scan
was trained on): YOLOE -- the glasses project's open-vocabulary detector and
its confidence floor -- outlines each of the WORDS it sees. Inside each
outline (shrunk a little, so the edge's background stays out) the scan's
own depth at that picture (splat_depths.py, the Scan view's blobs from where
the drone's camera stood) turns pixels into points, placed with the drone's
own pose (c2w_brain). Nothing from the simulator.

One picture's outline is only a sighting; scan_flat.py keeps a thing only
where several sightings from different pictures agree.

    python tools/scan_objects.py --record RECORD --depths DEPTHS.npz --cameras CAMERAS.npz \\
        --out DETECTIONS.npz                                                   (brain env)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

# The YOLOE weights: simulation/weights (setup/setup_brain.sh puts them there),
# else the spatial-agent-12 copy; if neither, ultralytics downloads them
# into simulation/weights the first time.
WEIGHTS = next((w for w in (Path(__file__).resolve().parent.parent / "weights",
                            Path.home() / "spatial-agent-12" / "weights")
                if (w / "yoloe-11l-seg.pt").is_file()),
               Path(__file__).resolve().parent.parent / "weights")

# The glasses' whole vocabulary (config/brain.json detection.vocabulary).
# Asked for all of it, not only the ten the map shows: with only ten words
# a counter or a cabinet has nowhere to go but "desk" or "table"; with its
# own word it goes there, and the ten stay clean. scan_flat.py keeps the ten.
WORDS = ["chair", "table", "sofa", "bed", "television", "refrigerator", "sink", "toilet", "bathtub", "shower",
         "washing machine", "kitchen counter", "cabinet", "wardrobe", "chest of drawers", "bookshelf", "desk",
         "potted plant", "lamp", "mirror", "door", "stool", "ottoman", "picture frame", "clock",
         "computer monitor", "printer", "box", "stove", "microwave", "trash can", "laundry basket", "bench",
         "fireplace", "piano", "rug", "person", "handbag", "toy"]
CONFIDENCE = 0.3       # the glasses' detection.confidence
SHRINK = 2             # pixels (of 480) off the outline's edge
DEPTH_SPREAD = 0.6     # m: a sighting's points within this of its middle depth
MOST = 400             # points kept per sighting


def detector():
    import ultralytics.utils.downloads as downloads

    original = downloads.attempt_download_asset

    def find(file, *args, **kwargs):
        local = WEIGHTS / Path(str(file)).name
        return str(local) if local.is_file() else original(file, *args, **kwargs)

    downloads.attempt_download_asset = find
    from ultralytics import YOLOE

    import os

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    here = os.getcwd()
    os.chdir(WEIGHTS)                    # where a first download lands
    try:
        model = YOLOE(str(WEIGHTS / "yoloe-11l-seg.pt"))
        model.set_classes(WORDS, model.get_text_pe(WORDS))
    finally:
        os.chdir(here)

    return model


def main(args):
    got = np.load(args.depths)
    depths, c2w, K = got["depth"], got["c2w"].astype(np.float64), got["K"].astype(np.float64)
    width, height = int(got["width"]), int(got["height"])
    cams = np.load(args.cameras)
    every = int(round(len(cams["frames"]) / len(depths)))
    frames = cams["frames"][::every][:len(depths)]
    assert np.allclose(cams["c2w_brain"][::every][:len(depths)], c2w, atol=1e-4), "depths and cameras disagree"
    record = Path(args.record).expanduser() / "frames"
    model = detector()
    rng = np.random.default_rng(0)
    vv, uu = np.mgrid[0:height, 0:width]
    rays = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1]], -1)
    kernel = np.ones((3, 3), np.uint8)

    points, owner, labels, confs, pictures = [], [], [], [], []
    began = time.time()

    for i, frame in enumerate(frames):
        rgb = cv2.imdecode(np.load(record / f"{int(frame):05d}.npz")["left_png"], cv2.IMREAD_COLOR)
        result = model.predict(np.ascontiguousarray(rgb[..., ::-1]), conf=CONFIDENCE, verbose=False)[0]

        if result.masks is None:
            continue

        scale = width / rgb.shape[1]
        depth = depths[i].astype(np.float32)

        for cls, conf, outline in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.masks.xy):
            if len(outline) < 3:
                continue

            mask = np.zeros((height, width), np.uint8)
            cv2.fillPoly(mask, [np.round(outline * scale).astype(np.int32)], 1)
            mask = cv2.erode(mask, kernel, iterations=SHRINK).astype(bool) & (depth > 0.15)

            if mask.sum() < 8:
                continue

            d = depth[mask]
            keep = np.abs(d - np.median(d)) < DEPTH_SPREAD
            ray, d = rays[mask][keep], d[keep]

            if len(d) > MOST:
                pick = rng.choice(len(d), MOST, replace=False)
                ray, d = ray[pick], d[pick]

            camera = np.c_[ray * d[:, None], d]
            world = camera @ c2w[i, :3, :3].T + c2w[i, :3, 3]
            points.append(world.astype(np.float32))
            owner.append(np.full(len(world), len(labels), np.int32))
            labels.append(int(cls))
            confs.append(float(conf))
            pictures.append(i)

        if i % 250 == 0:
            print(f"  {i}/{len(frames)} pictures, {len(labels)} sightings, {time.time() - began:.0f} s", flush=True)

    np.savez_compressed(args.out, points=np.concatenate(points), owner=np.concatenate(owner),
                        label=np.array(labels, np.int16), conf=np.array(confs, np.float32),
                        picture=np.array(pictures, np.int32), words=np.array(WORDS))
    tally = {w: labels.count(k) for k, w in enumerate(WORDS)}
    print(f"{len(frames)} pictures, {len(labels)} sightings in {time.time() - began:.0f} s: "
          + ", ".join(f"{w} {n}" for w, n in tally.items()) + f" -> {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", required=True)
    parser.add_argument("--depths", required=True, help="splat_depths.py's depth pictures")
    parser.add_argument("--cameras", required=True, help="the training set's cameras.npz (frame numbers)")
    parser.add_argument("--out", required=True)
    main(parser.parse_args())
