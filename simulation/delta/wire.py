"""Messages between the sim and the brain.

The two run in different conda envs -- Python 3.9 with Habitat, Python 3.10
with torch -- so they cannot import each other. They talk over a local TCP
socket instead, which is also how the real glasses will reach the laptop.

A message is a small JSON header plus any number of numpy arrays, sent raw:

    b"SAG1"  uint32 header length  header JSON  array bytes, in header order

No pickle. The ends run different Pythons and different numpy, pickle is not
portable between those, and it should never be read off a socket anyway.
"""

import collections
import json
import socket
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np


MAGIC = b"SAG1"

# Fail loudly on a corrupt stream instead of allocating gigabytes.
MAX_HEADER = 1 << 22


@dataclass
class Message:
    kind: str
    fields: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)


class Closed(Exception):
    """The other end hung up."""


class Link:
    """One end of the conversation. Safe to send from several threads."""

    def __init__(self, sock):
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._send_lock = threading.Lock()
        self.open = True

    def send(self, kind, fields=None, arrays=None):
        arrays = {
            name: np.ascontiguousarray(value)
            for name, value in (arrays or {}).items()
        }

        header = json.dumps(
            {
                "kind": kind,
                "fields": fields or {},
                "arrays": [
                    {
                        "name": name,
                        "dtype": value.dtype.str,
                        "shape": list(value.shape),
                    }
                    for name, value in arrays.items()
                ],
            }
        ).encode("utf-8")

        with self._send_lock:
            try:
                self.sock.sendall(MAGIC + struct.pack("<I", len(header)) + header)

                for value in arrays.values():
                    self.sock.sendall(memoryview(value).cast("B"))

            except OSError as error:
                self.open = False
                raise Closed(str(error)) from error

    def receive(self):
        """Block until a whole message has arrived."""
        prefix = self._exactly(8)

        if prefix[:4] != MAGIC:
            raise Closed("stream out of step: bad magic")

        (length,) = struct.unpack("<I", prefix[4:])

        if length > MAX_HEADER:
            raise Closed(f"header of {length} bytes is not believable")

        header = json.loads(self._exactly(length).decode("utf-8"))

        arrays = {}

        for spec in header["arrays"]:
            dtype = np.dtype(spec["dtype"])
            shape = tuple(spec["shape"])
            size = int(np.prod(shape)) * dtype.itemsize

            arrays[spec["name"]] = np.frombuffer(
                self._exactly(size), dtype=dtype
            ).reshape(shape)

        return Message(header["kind"], header["fields"], arrays)

    def _exactly(self, size):
        buffer = bytearray(size)
        view = memoryview(buffer)
        got = 0

        while got < size:
            try:
                count = self.sock.recv_into(view[got:], size - got)

            except OSError as error:
                self.open = False
                raise Closed(str(error)) from error

            if count == 0:
                self.open = False
                raise Closed("connection closed")

            got += count

        return buffer

    def close(self):
        self.open = False

        try:
            self.sock.shutdown(socket.SHUT_RDWR)

        except OSError:
            pass

        self.sock.close()


class Outbox:
    """Sending on a thread of its own, so whoever sends never waits for the
    other end to read.

    The brain once sat in send() for a quarter of an hour: the window had
    frozen and stopped reading, 4 MB of the brain's news filled the socket,
    and the brain's publishing thread -- which also does the autosave --
    stopped with it. Through an outbox the sender hands its message over and
    goes on. A kind in `newest_only` (the state, the replica: each says all
    there is to say) replaces one of its kind still waiting, so a reader
    that falls behind gets the newest, never a backlog; every other kind
    queues, in order, ahead of those.
    """

    def __init__(self, link, newest_only=()):
        self.link = link
        self._newest_only = set(newest_only)
        self._queue = collections.deque()
        self._newest = {}              # kind -> its newest message not sent yet
        self._sending = False
        self._wake = threading.Condition()
        threading.Thread(target=self._run, daemon=True, name="outbox").start()

    def flush(self, timeout):
        """Wait, up to `timeout` seconds, until everything handed over is
        sent. True if it was."""
        deadline = time.monotonic() + timeout

        with self._wake:
            while (self._queue or self._newest or self._sending) and self.link.open:
                left = deadline - time.monotonic()

                if left <= 0:
                    return False

                self._wake.wait(left)

        return True

    def send(self, kind, fields=None, arrays=None):
        """Hand a message over. Raises Closed once the link has."""
        if not self.link.open:
            raise Closed("connection closed")

        with self._wake:
            if kind in self._newest_only:
                self._newest[kind] = (kind, fields, arrays)
            else:
                self._queue.append((kind, fields, arrays))

            self._wake.notify_all()     # the sending thread, not only a flush() waiting

    def _run(self):
        while True:
            with self._wake:
                while not self._queue and not self._newest:
                    self._wake.wait()

                # In turn among the newest-only kinds: one taken out goes to
                # the back when it comes again.
                message = self._queue.popleft() if self._queue else self._newest.pop(next(iter(self._newest)))
                self._sending = True

            try:
                self.link.send(*message)
            except Closed:
                return
            finally:
                with self._wake:
                    self._sending = False
                    self._wake.notify_all()


def serve(host, port):
    """Listen, wait for the one sim that will connect, and return its Link."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)

    try:
        sock, _ = server.accept()

    finally:
        server.close()

    return Link(sock)


def connect(host, port, timeout=120.0, should_stop=None):
    """Connect to the brain, retrying while it starts up."""
    deadline = time.monotonic() + timeout

    while True:
        try:
            sock = socket.create_connection((host, port), timeout=5.0)

            # The timeout was for connecting only. Left on, every quiet
            # moment longer than it would look like a dropped connection.
            sock.settimeout(None)

            return Link(sock)

        except OSError:
            if time.monotonic() > deadline or (should_stop and should_stop()):
                raise

            time.sleep(0.5)
