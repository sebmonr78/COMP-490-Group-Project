"""How high the drone is -- worked out from its own rangefinder.

The map measures every height down from the lenses, so the brain has to know
how high the lenses are above the FLOOR. On the ground that is the sphere's
radius. In the air it used to be sent by the simulator, which is the answer
key. Now it comes from the down-facing rangefinder (config/rig.json).

The catch is that the rangefinder measures down to whatever is below, and
the floor is only sometimes what is below:

    r            the reading: sensor to the nearest surface below
    lens         the lenses' height above the floor -- what the map needs
    surface      the height of what is under the drone: 0 over the floor,
                 0.75 over a table

    r + below_lens  =  lens - surface

One equation, two unknowns. What tells them apart is speed. The drone cannot
climb or sink faster than its motors allow -- 0.8 m/s, 8 cm a frame -- but
flying off the edge of a table changes the reading by half a metre in one
frame. So:

    the reading changes slowly  ->  the drone moved: lens follows it, the
                                    surface under it stays what it was
    it jumps                    ->  the ground changed under it: the lens
                                    stays put, and the jump is the new
                                    surface's height

This is the terrain estimator a PX4 flight controller runs. A jump back to
within a few centimetres of the floor is taken as the floor again, so small
errors over furniture do not stay behind once the drone is clear of it.

A jump also has to be big: 10 cm or more. The sensor's cone is 15 degrees
wide and answers with the nearest echo, so something low near the drone --
a rug's edge, a chair's foot -- slips in and out of it by a few centimetres
at a time. Taken for furniture, such a step stayed behind when the thing
drifted back out of the cone gradually, and the brain landed believing it
was still 9 cm up. Read as the drone rising and sinking instead, it cancels
itself out when the thing leaves.

Speed alone fails on STAIRS. Climbing at 0.8 m/s while crossing a 0.18 m
step, the drone rises 8 cm and the step rises 18 in the same tenth of a
second; the reading changes by only 10, slowly enough to pass for climbing,
and the brain took the stairs for floor. So when the flight controller's
vertical speed is known (accelerometer and barometer), it is used instead:
the drone's own climb is subtracted from the change in the reading, and
whatever is left over, 10 cm or more, is the ground. With no echo at all,
the climb rate alone carries the height along until there is one.

Smaller leftovers, with the climb rate, are not thrown away either. Seen by
hand: something 12 cm tall came into the cone in one step -- a surface --
and slid back out of it a few centimetres a frame, which passed for the
drone sinking. The surface stayed, the drone landed believing it sat 14 cm
up, and the floor in front of it rose into the obstacle band of the map.
So with a climb rate, the height follows the drone's own climb, pulled
toward the reading only gently (CORRECTION, enough to cancel the climb
rate's slow drift), and the surface takes up the rest of every change: a
thing leaving the cone slowly now fades out, and nothing stays behind.
"""


class Height:
    """Lens height above the floor, and the surface under the drone."""

    # A change in the reading this many times faster than the drone can climb
    # is the ground changing, not the drone. 1.5x leaves room for noise and
    # for a frame that arrives late.
    JUMP_FACTOR = 1.5

    # The smallest change that can count as the ground changing, and the
    # nearest to the floor a surface can be and not BE the floor: a rug, a
    # door's threshold, a foot of a chair at the edge of the cone.
    MIN_JUMP = 0.10
    FLOOR_TOLERANCE = 0.10

    # Frames arrive about ten a second, sometimes closer together. Over a very
    # short gap even noise looks fast, so speeds are judged over at least this.
    MIN_INTERVAL = 0.1

    # With a climb rate: how far each reading pulls the height toward itself,
    # per update. 0.1 at ten readings a second is a one-second time constant
    # -- the climb rate's drift of a centimetre a second costs about 1 cm.
    CORRECTION = 0.1

    def __init__(self, ground_lens_height, below_lens, max_climb_speed):
        self.ground_lens = float(ground_lens_height)
        self.below_lens = float(below_lens)
        self.jump_speed = self.JUMP_FACTOR * float(max_climb_speed)

        # It starts on the floor: that is where a drone is switched on.
        self.lens = self.ground_lens
        self.surface = 0.0
        self.reading = None
        self.jumps = 0

        self._stamp = None             # time of the last update
        self._above = None             # lens above the surface, last echo

    @property
    def altitude(self):
        """How high the drone's underside is above the floor."""
        return max(0.0, self.lens - self.ground_lens)

    def update(self, reading, stamp, climb_rate=None, landed=False):
        """Take one rangefinder reading (metres, or None) and return the
        altitude it implies. `climb_rate` is the flight controller's vertical
        speed, m/s, up positive, or None if there is none. `landed` is the
        flight controller's own word that the drone is resting on what is
        under it (PX4's land detector): the height is then known, whatever
        the rangefinders say or do not -- a laser cannot read under 20 cm,
        and with nothing else to hold it the height drifted a metre on the
        climb rate alone (~/delta-speedtest/height_ablation.py)."""
        self.reading = reading

        stamp = float(stamp)
        dt = 0.0 if self._stamp is None else max(0.0, stamp - self._stamp)
        self._stamp = stamp

        # Resting, and too close to what it rests on for the rangefinder to
        # answer: the lenses are their own height above that. (Resting on a
        # table's edge with the beam past it, the rangefinder does answer,
        # with the floor -- and is used, below, as ever.)
        if landed and reading is None:
            self.lens = self.ground_lens + max(0.0, self.surface)
            self._above = None
            return self.altitude

        # How far the drone itself rose since the last update, if known.
        rose = None if climb_rate is None else float(climb_rate) * dt

        # No echo -- out of range, or a soft surface that swallowed it. The
        # climb rate carries the height along; without one, it stands.
        if reading is None:
            if rose is not None:
                self.lens = max(self.ground_lens, self.lens + rose)

            self._above = None
            return self.altitude

        above = float(reading) + self.below_lens
        lens_now = self.lens + (rose or 0.0)
        jumped = False

        if self._above is not None:
            change = above - self._above

            if rose is not None:
                # Whatever the drone's own climb does not explain.
                jumped = abs(change - rose) >= self.MIN_JUMP
            else:
                jumped = abs(change) >= max(
                    self.MIN_JUMP, self.jump_speed * max(dt, self.MIN_INTERVAL)
                )
        elif rose is not None:
            # The echo is back after a gap. The climb rate kept the height;
            # whatever is under the drone now is measured against it.
            jumped = True

        if jumped:
            # The ground changed under the drone. The lens is where its own
            # motion put it; the surface is whatever now puts it that far up.
            self._set_surface(lens_now - above)
            self.jumps += 1
        elif rose is not None:
            # The drone's own climb says where the lens is; the reading says
            # it more precisely but cannot tell a slope from a climb. Lean on
            # the climb, let the reading pull gently, and let the surface take
            # up whatever is left.
            pulled = lens_now + self.CORRECTION * ((above + self.surface) - lens_now)
            self._set_surface(pulled - above)

        self.lens = max(self.ground_lens, above + self.surface)
        self._above = above

        return self.altitude

    def _set_surface(self, surface):
        """A surface this close to the floor IS the floor."""
        self.surface = 0.0 if abs(surface) < self.FLOOR_TOLERANCE else surface
