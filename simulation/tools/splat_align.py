"""Put a scan in the same frame as the maps beside it.

The drone's map starts wherever the drone was switched on, so its world
has its own origin and its own north -- on this house, 191 degrees round
from the truth's. Its grids and its point cloud were already turned into
the house's frame; its scan was not, so it sat somewhere else entirely and
the viewer had to jump every time you switched between them.

The turn and shift are read off the cameras themselves: the same pictures
have a pose in the drone's world and a pose in the true one, and the one
rigid motion that best takes the first to the second is the answer
(Kabsch). It is a move of the whole scan, not a correction of it -- the
blobs keep their shape, their size and their places relative to each
other, so nothing about what the drone got right or wrong changes.

    python tools/splat_align.py web/data/drone.splat \\
        ~/delta-speedtest/splat/scan-drone/cameras.npz

Overwrites the .splat in place, and says how well the two worlds agree.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

BLOB = np.dtype([("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])


def rigid(a, b):
    """The one turn and shift that best takes points `a` onto points `b`."""
    middle_a, middle_b = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - middle_a).T @ (b - middle_b))
    mirror = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    turn = vt.T @ mirror @ u.T

    return turn, middle_b - turn @ middle_a


def quaternion_of(turn):
    """A rotation matrix as a (w, x, y, z) quaternion."""
    trace = np.trace(turn)

    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (turn[2, 1] - turn[1, 2]) / s
        y = (turn[0, 2] - turn[2, 0]) / s
        z = (turn[1, 0] - turn[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(turn)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + turn[i, i] - turn[j, j] - turn[k, k]) * 2
        parts = [0.0, 0.0, 0.0]
        parts[i] = 0.25 * s
        parts[j] = (turn[j, i] + turn[i, j]) / s
        parts[k] = (turn[k, i] + turn[i, k]) / s
        w = (turn[k, j] - turn[j, k]) / s
        x, y, z = parts

    out = np.array([w, x, y, z], np.float64)

    return out / np.linalg.norm(out)


def spin(left, right):
    """One quaternion after another, both (w, x, y, z)."""
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right.T

    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=1)


def main(args):
    blobs = np.fromfile(args.splat, dtype=BLOB)
    cameras = np.load(args.cameras)

    here = cameras["c2w_brain"][:, :3, 3]
    there = cameras["c2w_true"][:, :3, 3]
    turn, shift = rigid(here, there)

    off = np.linalg.norm(here @ turn.T + shift - there, axis=1)
    angle = np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))

    was = blobs["p"].copy()
    blobs["p"] = (blobs["p"].astype(np.float64) @ turn.T + shift).astype(np.float32)

    was_q = (blobs["r"].astype(np.float64) - 128) / 128
    length = np.linalg.norm(was_q, axis=1, keepdims=True)
    was_q /= np.where(length > 1e-6, length, 1.0)
    now_q = spin(quaternion_of(turn), was_q)
    blobs["r"] = np.clip(np.round(now_q * 128 + 128), 0, 255).astype(np.uint8)

    blobs.tofile(args.splat)

    moved = np.linalg.norm(blobs["p"] - was, axis=1)
    middle = blobs["p"].mean(axis=0)

    print(f"{len(blobs):,} blobs moved into the house's frame")
    print(f"  turned {angle:.1f} degrees, shifted {np.linalg.norm(shift):.2f} m")
    print(f"  the two worlds then agree to {np.median(off) * 100:.1f} cm "
          f"(90th {np.percentile(off, 90) * 100:.1f} cm) over "
          f"{len(here):,} cameras")
    print(f"  every blob moved {moved.min():.1f}-{moved.max():.1f} m; "
          f"middle now {np.round(middle, 2).tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splat")
    parser.add_argument("cameras")

    main(parser.parse_args())
