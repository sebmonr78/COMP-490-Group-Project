"""Fast-FoundationStereo (NVIDIA, where.FFS_REPO, weights
c-ffs) as a helper: pictures in on stdin, depth out on stdout (pipe_proto).

    serve_ffs.py FX BASELINE         (ffs env)
receives [left, right] (H x W x 3 uint8), sends [depth float32 H x W] =
fx * baseline / disparity (0 where there is no disparity), as the repo's
run_demo.py computes it.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from where import FFS_REPO as REPO                           # noqa: E402

sys.path.insert(0, str(REPO))
import pipe_proto as proto                                   # noqa: E402

out = sys.stdout.buffer
sys.stdout = sys.stderr

import torch                                                 # noqa: E402
from core.utils.utils import InputPadder                     # noqa: E402
from Utils import AMP_DTYPE                                  # noqa: E402

fx, baseline = float(sys.argv[1]), float(sys.argv[2])
torch.autograd.set_grad_enabled(False)
model = torch.load(str(REPO / "weights" / "c-ffs" / "model_best_bp2_serialize.pth"), map_location="cpu",
                   weights_only=False)
from omegaconf import open_dict                              # noqa: E402

# The c-ffs weights' saved settings lack `normalize`, which forward() reads;
# the functions it is passed to default to True.
with open_dict(model.args):
    model.args.valid_iters = 8
    model.args.max_disp = 192
    model.args.setdefault("normalize", True)
model.cuda().eval()
proto.send_json(out, {"ready": "ffs"})

while True:
    try:
        left, right = proto.receive(sys.stdin.buffer)
    except EOFError:
        break
    h, w = left.shape[:2]
    a = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
    b = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(a.shape, divis_by=32, force_square=False)
    a, b = padder.pad(a, b)
    with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
        disp = model.forward(a, b, iters=8, test_mode=True, optimize_build_volume="pytorch1")
    disp = padder.unpad(disp.float()).data.cpu().numpy().reshape(h, w).clip(0, None)
    depth = np.where(disp > 0.5, fx * baseline / np.maximum(disp, 1e-6), 0.0).astype(np.float32)
    proto.send_arrays(out, [depth])
