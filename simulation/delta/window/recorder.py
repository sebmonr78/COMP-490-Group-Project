"""The run on disk, for building maps away from the drone (--record DIR).

What an offload computer would be sent -- every third frame's stereo pair
(full size, PNG) and lidar ring, and the IMU's tilt it was taken at -- so a bigger depth
model and the slower maps can be made from it after (or beside) the drive,
with the brain's own poses from its lidar_slam.jsonl.

And in inputs.jsonl, every frame's sensor readings as the brain got them --
IMU, gyro, axle, flow, rangefinders, the lidar ring -- so its localization
can be run again on the same drive, changed, in seconds.

Kept apart, in truth.jsonl, where the drone really was at EVERY frame: the
examiner's, for scoring those maps and drawing the answer, never for
building them.

The pictures are written on a thread of their own, so the window never
waits on the disk.
"""

import json
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

from delta.rig import intrinsics_for

EVERY = 3              # every third frame: ~3 a second at 9 frames a second

# What a frame may carry that a sensor measured (tests/test_brain.py's
# SENSOR_FIELDS): nothing oracle goes into inputs.jsonl.
SENSORS = ("stamp", "imu_yaw", "imu_pitch", "imu_roll", "gyro_yaw", "odometer", "flow", "range_down",
           "range_laser", "climb_rate", "landed")


class Recorder:
    def __init__(self, folder, rig, lidar):
        self.folder = Path(folder)
        (self.folder / "frames").mkdir(parents=True, exist_ok=True)
        self.hfov = float(rig.camera(rig.stereo_pair[0]).hfov)
        self._truth = open(self.folder / "truth.jsonl", "w")
        self._inputs = open(self.folder / "inputs.jsonl", "w")
        self._pending = {}
        self._queue = queue.Queue(maxsize=64)
        self.dropped = 0
        (self.folder / "meta.json").write_text(json.dumps({
            "every": EVERY,
            "baseline": float(rig.baseline),
            "hfov": self.hfov,
            "bearings": None if lidar is None else [float(b) for b in lidar.bearings],
            "lidar_above_lens": None if lidar is None else lidar.above_lens,
        }, indent=1))
        threading.Thread(target=self._write, daemon=True).start()

    def truth(self, frame_id, stamp, seen, heading, pitch, altitude, flying, floor_y):
        """Where the drone really was at this frame (the examiner's)."""
        self._truth.write(json.dumps({
            "frame": frame_id, "t": round(stamp, 3),
            "lens": [round(v, 4) for v in seen["true_position"]],
            "rotation": [round(v, 6) for v in seen["true_rotation"]],
            "heading": round(float(heading), 5), "pitch": round(float(pitch), 5),
            "altitude": round(float(altitude), 4), "flying": bool(flying), "floor_y": round(float(floor_y), 4),
        }) + "\n")

    def inputs(self, frame_id, fields, lidar):
        """Every frame's sensor readings, as sent to the brain."""
        note = {"frame": frame_id, **{k: fields[k] for k in SENSORS if k in fields}}

        # The ring unrounded: a replay has to be the same drive to the bit.
        if lidar is not None:
            note["lidar"] = [None if not np.isfinite(r) else float(r) for r in lidar]

        self._inputs.write(json.dumps(note) + "\n")

    def wanted(self, frame_id):
        return frame_id % EVERY == 0

    def sensors(self, frame_id, fields):
        """What the brain was told with this frame that the maps need."""
        self._pending[frame_id] = {k: fields[k] for k in ("stamp", "imu_pitch", "imu_roll") if k in fields}

    def pictures(self, frame_id, left, right, lidar):
        note = self._pending.pop(frame_id, None)

        if note is None:
            return

        try:
            self._queue.put_nowait((frame_id, note, left, right, lidar))
        except queue.Full:
            self.dropped += 1

    def close(self):
        self._queue.put(None)
        self._truth.close()
        self._inputs.close()

    def _write(self):
        while True:
            item = self._queue.get()

            if item is None:
                return

            # The pictures as sent, full size, as lossless PNG: halved, the
            # offload's stereo matched half the disparity and its 2D map lost
            # 0.02 (render_views.py in ~/delta-speedtest).
            frame_id, note, left, right, lidar = item
            h, w = left.shape[:2]
            K = intrinsics_for(w, h, self.hfov)
            np.savez(self.folder / "frames" / f"{frame_id:05d}.npz",
                     left_png=cv2.imencode(".png", np.ascontiguousarray(left[..., :3]))[1],
                     right_png=cv2.imencode(".png", np.ascontiguousarray(right[..., :3]))[1],
                     K=K.astype(np.float32), lidar=np.full(0, np.nan, np.float32) if lidar is None else lidar,
                     **{k: np.float64(v) for k, v in note.items()})
