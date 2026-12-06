"""Numpy arrays and JSON over a pipe, between Pythons in different conda
envs (the sim's, the brain's, Fast-FoundationStereo's) -- the depth and
detection helpers cannot share a process with Habitat: PyTorch's CUDA and
Habitat's renderer crash together.

A message: uint32 kind (0 arrays, 1 json), then
    arrays: uint32 count, per array: uint8 dtype code, uint8 ndim, uint32 x ndim shape, raw bytes
    json:   uint32 length, utf-8 bytes
"""
import json
import struct

import numpy as np

DTYPES = [np.uint8, np.float32, np.float16, np.int32]


def _read(stream, n):
    data = b""
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError("pipe closed")
        data += chunk
    return data


def send_arrays(stream, arrays):
    out = [struct.pack("<II", 0, len(arrays))]
    for a in arrays:
        a = np.ascontiguousarray(a)
        code = next(i for i, d in enumerate(DTYPES) if a.dtype == d)
        out.append(struct.pack("<BB", code, a.ndim) + struct.pack(f"<{a.ndim}I", *a.shape))
        out.append(a.tobytes())
    stream.write(b"".join(out))
    stream.flush()


def send_json(stream, value):
    data = json.dumps(value).encode()
    stream.write(struct.pack("<II", 1, len(data)) + data)
    stream.flush()


def receive(stream):
    kind, n = struct.unpack("<II", _read(stream, 8))
    if kind == 1:
        return json.loads(_read(stream, n).decode())
    arrays = []
    for _ in range(n):
        code, ndim = struct.unpack("<BB", _read(stream, 2))
        shape = struct.unpack(f"<{ndim}I", _read(stream, 4 * ndim))
        dtype = np.dtype(DTYPES[code])
        size = int(np.prod(shape)) * dtype.itemsize
        arrays.append(np.frombuffer(_read(stream, size), dtype).reshape(shape).copy())
    return arrays
