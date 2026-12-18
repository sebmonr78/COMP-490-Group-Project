"""The window's end of the cable to the brain (the protocol is delta/wire.py).

Exactly what will connect the real drone to the laptop: the window sends the
sensors' readings, the brain sends back its state -- where it thinks it is,
its maps, its replica.
"""

import queue
import threading
import time

from delta import wire


class BrainLink:
    """The connection, from the sim's side. Receiving runs on its own thread;
    Habitat is only ever touched from the main one."""

    def __init__(self, host, port, hello):
        self.host, self.port, self.hello = host, port, hello
        self.link = None
        self.ready = False
        self.state = None
        self.state_arrays = {}
        self.state_at = None           # when the last state arrived
        self.replica = None            # the brain's 3D replica, when sent
        self.said = queue.Queue()
        self.error = None
        self.closed = False

        threading.Thread(target=self._run, daemon=True, name="brain-link").start()

    def _run(self):
        try:
            link = wire.connect(self.host, self.port, timeout=300.0,
                                should_stop=lambda: self.closed)
            link.send("hello", self.hello)
            # Frames go through an outbox, newest only: sent straight from
            # the window's loop, a brain not reading yet -- still loading
            # Depth Anything -- held the whole window still for 7 s while
            # its pictures filled the socket. The brain only ever works on
            # the newest frame anyway, and every reading in one is a total
            # (heading, distance rolled, range), so a frame passed over
            # loses nothing.
            self.outbox = wire.Outbox(link, newest_only=("frame",))
            self.link = link

            while not self.closed:
                message = self.link.receive()

                if message.kind == "say":
                    self.said.put((message.fields["kind"], message.fields["text"]))
                elif message.kind == "status":
                    # The glasses spoke; DELTA writes a line in the log.
                    self.said.put(("system", message.fields["text"]))
                elif message.kind == "state":
                    self.state, self.state_arrays = message.fields, message.arrays
                    self.state_at = time.monotonic()
                elif message.kind == "replica":
                    # (cube indices, colours, the fields): a new tuple each
                    # time, which is also how the view knows to redraw.
                    info = dict(message.fields)
                    info["ceiling"] = message.arrays.get("ceiling")
                    info["ceiling_cube"] = message.arrays.get("ceiling_cube")
                    self.replica = (message.arrays["index"], message.arrays["colour"], info)
                elif message.kind == "ready":
                    self.ready = True

        except (wire.Closed, OSError) as error:
            if not self.closed:
                self.error = str(error)

    @property
    def connected(self):
        return self.link is not None and self.link.open and self.error is None

    def send(self, kind, fields=None, arrays=None):
        """Hand a message to the outbox; never waits for the brain."""
        if self.connected:
            try:
                self.outbox.send(kind, fields, arrays)
            except (wire.Closed, OSError) as error:
                self.error = str(error)

    def close(self):
        if self.connected:
            self.send("bye")
            # Out before the window exits, so the brain saves on a goodbye
            # and not on a dropped connection.
            self.outbox.flush(timeout=3.0)

        self.closed = True
