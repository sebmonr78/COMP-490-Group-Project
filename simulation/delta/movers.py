"""Things that move, appear and go while the drone maps -- for testing that
the brain leaves what moves out of its map, and notices what came and went.

    person  a 1.7 m tall, 0.5 m wide cylinder walking back and forth
    box     a 0.6 x 0.6 m box, 0.7 m tall, put down and taken away

Habitat's own primitives, moved by us (KINEMATIC: nothing here calls
step_physics). The window's house has them, so the rangefinders hit them;
the camera process keeps a copy of each (mirror()), so the cameras and the
lidar see them too.

The examiner's only. The brain is never told about them -- it sees them,
as it would a person walking past, or does not.
"""

import math

import magnum as mn

import habitat_sim

# name -> (Habitat primitive, scale (half-sizes: the primitives are 2 m
# across), height of its centre above the floor).
SHAPES = {
    "person": ("cylinderSolid", (0.25, 0.85, 0.25), 0.85),
    "box": ("cubeSolid", (0.3, 0.35, 0.3), 0.35),
}


def _make(simulator, shape):
    """A new object of one of SHAPES, registered once per house."""
    template_manager = simulator.get_object_template_manager()
    name = f"delta_mover_{shape}"

    if not template_manager.get_template_handles(name):
        primitive, scale, _ = SHAPES[shape]
        handle = template_manager.get_template_handles(primitive)[0]
        template = template_manager.get_template_by_handle(handle)
        template.scale = mn.Vector3(*scale)
        template_manager.register_template(template, name)

    obj = simulator.get_rigid_object_manager().add_object_by_template_handle(name)
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    return obj


class Movers:
    """The things that move or change in the window's house."""

    def __init__(self, simulator, floor_y):
        self.simulator = simulator
        self.floor_y = float(floor_y)
        self.things = {}           # name -> dict(shape, obj, a, b, speed, along)
        # name -> (shape, [(x, z), ...]): every floor point each one has stood
        # on, 5 cm apart, kept after it is taken away -- for the examiner.
        self.history = {}

    def add(self, name, shape, a, b=None, speed=0.0):
        """Put `shape` down at floor point `a` (Habitat x, z) -- walking to
        `b` and back at `speed` m/s, if given."""
        self.remove(name)
        obj = _make(self.simulator, shape)
        self.things[name] = {"shape": shape, "obj": obj, "a": tuple(a), "b": tuple(b or a),
                             "speed": float(speed), "along": 0.0}
        self._place(self.things[name])

    def remove(self, name):
        thing = self.things.pop(name, None)

        if thing is not None:
            self.simulator.get_rigid_object_manager().remove_object_by_id(thing["obj"].object_id)

    def step(self, dt):
        """Walk every walker on, back and forth along its line."""
        for thing in self.things.values():
            length = math.dist(thing["a"], thing["b"])

            if thing["speed"] > 0 and length > 1e-6:
                thing["along"] = (thing["along"] + thing["speed"] * dt) % (2.0 * length)
                self._place(thing)

    def _place(self, thing):
        (ax, az), (bx, bz) = thing["a"], thing["b"]
        length = math.dist(thing["a"], thing["b"])
        f = 0.0 if length < 1e-6 else thing["along"] / length
        f = f if f <= 1.0 else 2.0 - f                      # and back
        centre = SHAPES[thing["shape"]][2]
        x, z = ax + f * (bx - ax), az + f * (bz - az)
        thing["obj"].translation = mn.Vector3(x, self.floor_y + centre, z)

        name = next(n for n, t in self.things.items() if t is thing)
        shape, points = self.history.setdefault(name, (thing["shape"], []))

        if not points or math.dist(points[-1], (x, z)) >= 0.05:
            points.append((x, z))

    def poses(self):
        """[(name, shape, [x, y, z])] in Habitat's frame: for the camera
        process's copy, and for the examiner's notes."""
        return [(name, t["shape"], [float(v) for v in t["obj"].translation]) for name, t in self.things.items()]


def mirror(simulator, poses, objects):
    """Make the camera process's house match `poses` (Movers.poses()):
    `objects` is its name -> (shape, object) dict, kept between calls."""
    wanted = {name: (shape, xyz) for name, shape, xyz in poses or []}

    for name in list(objects):
        if name not in wanted or objects[name][0] != wanted[name][0]:
            simulator.get_rigid_object_manager().remove_object_by_id(objects.pop(name)[1].object_id)

    for name, (shape, xyz) in wanted.items():
        if name not in objects:
            objects[name] = (shape, _make(simulator, shape))

        objects[name][1].translation = mn.Vector3(*xyz)
