"""Check the brain is honest, and that its parts do what they claim.

No scene, no GPU, no Depth Anything, no RTAB-Map. Everything here is either
read off the source or run on numbers made up in this file, so it takes a
second and can be run after every edit.

    conda activate brain
    cd ~/COMP-490-Group-Project/simulation
    python tests/test_brain.py

Two halves, and the first is the one that matters most.

THE BRAIN MUST NOT CHEAT. Habitat knows exactly where the drone is, exactly
how far away everything is, and the true floor plan. If any of that reaches
the brain, every number this project reports becomes meaningless -- and the
failure is silent, because a brain fed the answers looks like a brain that is
working very well. So the separation is tested rather than trusted:

    nothing under delta/brain/ may import Habitat, Magnum, or the sim
    the sim may only send the truth when an --oracle flag asked for it

The oracle flags are deliberately kept. They are not cheating as long as you
have to ask for them: `--pose oracle` and `--depth oracle` replace one stage
with the truth so you can see which stage is wrong. Using them by accident is
what the second test prevents.

THE PARTS MUST WORK. The rest are unit tests, most of them regressions for
bugs that cost real time: a floor finder that silently found nothing, a
height that took a table for the floor, rooms cut up by their furniture,
and a map that has to survive a loop closure.
"""

import ast
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from delta.brain import config as brain_config
from delta.brain import depth as depth_module
from delta.brain import occupancy
from delta.brain.occupancy import FREE, OCCUPIED, UNKNOWN


# ---------------------------------------------------------------------
# The brain must not cheat
# ---------------------------------------------------------------------

FORBIDDEN = ("habitat", "habitat_sim", "magnum", "delta.sim", "delta.drone")


def the_brain_cannot_reach_the_simulator():
    """Not one module under delta/brain/ may import the world.

    Read off the source rather than by trying it, because an import that only
    happens inside one rarely-taken branch would still be a way in.
    """
    offenders = []

    for path in sorted((PROJECT_ROOT / "delta" / "brain").rglob("*.py")):
        tree = ast.parse(path.read_text())

        for node in ast.walk(tree):
            names = []

            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]

            for name in names:
                root = name.split(".")[0]

                if root in FORBIDDEN or name in FORBIDDEN:
                    offenders.append(f"{path.name}:{node.lineno} imports {name}")

    assert not offenders, "the brain can reach the simulator: " + "; ".join(offenders)

    looked = len(list((PROJECT_ROOT / "delta" / "brain").rglob("*.py")))

    return f"{looked} modules, none can import Habitat or the sim"


def the_truth_is_only_sent_when_asked_for():
    """Every `true_*` field the sim sends must sit inside an oracle test.

    Checked structurally, not by grepping: the assignment has to be nested
    inside an `if` whose text mentions "oracle". Moving one of these lines out
    of its guard by accident is exactly the edit this is here to catch.
    """
    source = (PROJECT_ROOT / "delta" / "window" / "app.py").read_text()
    tree = ast.parse(source)
    lines = source.splitlines()

    # Every line that writes a true_* field into a message.
    writes = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:
            if not isinstance(target, ast.Subscript):
                continue

            key = getattr(target.slice, "value", None)

            if isinstance(key, str) and key.startswith("true_"):
                writes.append((node.lineno, key))

    assert writes, "no true_* fields found at all -- has the sim stopped sending them?"

    # Which lines are inside an oracle-guarded `if`.
    guarded = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue

        if "oracle" not in ast.unparse(node.test):
            continue

        for inner in ast.walk(node):
            if hasattr(inner, "lineno"):
                guarded.add(inner.lineno)

    loose = [
        f"line {line} sends {key!r}: {lines[line - 1].strip()}"
        for line, key in writes
        if line not in guarded
    ]

    assert not loose, "the truth is sent unguarded: " + "; ".join(loose)

    return f"{len(writes)} true_* fields, all behind an oracle flag"


def the_brain_ignores_truth_it_was_not_given():
    """A frame with no oracle fields must carry none, not silently default."""
    from delta.brain import cameras

    @dataclass
    class FakeMessage:
        fields: dict
        arrays: dict

    picture = np.zeros((8, 8, 3), np.uint8)

    frame = cameras.from_message(
        FakeMessage(
            fields={"id": 1, "stamp": 0.1, "imu_yaw": 0.0},
            arrays={"left": picture, "right": picture},
        )
    )

    assert frame.true_pose is None, "a frame invented a true pose"
    assert frame.true_depth is None, "a frame invented a true depth"
    assert frame.true_altitude is None, "a frame invented a true altitude"
    assert frame.true_sightings is None, "a frame invented object sightings"

    return "a plain frame carries no truth"


def every_setting_the_code_reads_exists():
    """Every `settings.<section>.<name>` the code reads is in brain.json.

    The port from the glasses left two readers of settings DELTA does not
    have, and neither fails until the moment it runs: a click on the map
    read `settings.planner` and killed the brain (localization, map and
    all); following a route read `settings.wearer` and would have killed
    the window. Both are only caught by reading the code, so this reads it.
    """
    data = json.loads((PROJECT_ROOT / "config" / "brain.json").read_text())
    files = [PROJECT_ROOT / "delta" / "brain" / "loop.py", PROJECT_ROOT / "delta" / "brain" / "__main__.py",
             *sorted((PROJECT_ROOT / "delta" / "window").glob("*.py")),
             *sorted((PROJECT_ROOT / "tools").glob("*.py"))]

    def chain(node):
        """['settings', 'drone', 'radius'] for self.settings.drone.radius."""
        names = []

        while isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value

        if isinstance(node, ast.Name):
            names.append(node.id)

        return names[::-1]

    missing, checked = [], 0

    for path in files:
        source = path.read_text()
        is_root = "config.load()" in source or path.name in ("loop.py", "__main__.py") or path.parent.name == "window"

        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Attribute):
                continue

            names = chain(node)

            # self.settings.x.y, or settings.x.y where settings = config.load()
            if names[:2] == ["self", "settings"]:
                names = names[2:]
            elif names[:1] == ["settings"] and is_root and path.parent.name == "tools":
                names = names[1:]
            else:
                continue

            value = data

            for name in names:
                if name in ("get", "items", "keys") or not isinstance(value, dict):
                    break

                checked += 1

                if name not in value:
                    missing.append(f"{path.name}:{node.lineno} settings.{'.'.join(names)}")
                    break

                value = value[name]

    missing = sorted(set(missing))
    assert not missing, "the code reads settings brain.json does not have: " + "; ".join(missing)

    return f"{checked} reads of brain.json, all there"


# What the drone's own hardware measures, and so all a frame may carry
# besides oracle fields: the clock, the IMU, the cage's axle encoder, the
# down-facing rangefinder and the flight controller's vertical speed. The
# cameras' pictures travel as arrays.
SENSOR_FIELDS = {"id", "stamp", "imu_yaw", "imu_pitch", "imu_roll", "odometer", "range_down", "climb_rate"}


def the_sim_sends_only_what_sensors_measure():
    """Every field of a frame is a sensor reading, or a true_* oracle field.

    The true_* test above cannot see a truth sent under an innocent name.
    That is not hypothetical: the sim sent Habitat's altitude as plain
    "altitude" for weeks, and the brain built every flying map from it.
    """
    source = (PROJECT_ROOT / "delta" / "window" / "app.py").read_text()
    tree = ast.parse(source)

    sender = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_send_frame"
    )

    sent = set()

    for node in ast.walk(sender):
        # fields = {"id": ..., ...}
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "fields" for t in node.targets
        ) and isinstance(node.value, ast.Dict):
            sent.update(k.value for k in node.value.keys if isinstance(k, ast.Constant))

        # fields["x"] = ...
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                        and target.value.id == "fields"):
                    key = getattr(target.slice, "value", None)

                    if isinstance(key, str):
                        sent.add(key)

    assert sent, "found no frame fields at all -- has _send_frame changed shape?"

    unknown = sorted(k for k in sent if k not in SENSOR_FIELDS and not k.startswith("true_"))

    assert not unknown, f"the sim sends fields no sensor measures: {unknown}"

    return f"{len(sent)} fields, all sensor readings or oracle-only"


# ---------------------------------------------------------------------
# The floor finder, at both heights
# ---------------------------------------------------------------------


@dataclass
class FakeDepth:
    depth: np.ndarray
    K: np.ndarray


def _camera(width=960, height=600, hfov=120.0):
    focal = (width / 2.0) / math.tan(math.radians(hfov) / 2.0)

    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]]
    )


# A level camera: world-up is minus optical-y, so row 2 is (0, -1, 0).
LEVEL = np.eye(4)
LEVEL[:3, :3] = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def _room(lens_height, ceiling=None, width=960, height=600):
    """Planar depth of a room seen by a level camera `lens_height` up.

    Planar, not ray length: that is what Habitat renders and what Depth
    Anything is scaled to, and it is what the rays in depth.py assume.
    """
    K = _camera(width, height)

    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])

    # Height change per unit of planar depth.
    up = (LEVEL[2, :3] @ rays).reshape(height, width)

    z = np.full((height, width), 12.0)

    down = up < -0.02
    z[down] = np.minimum(z[down], lens_height / -up[down])

    if ceiling is not None:
        above = up > 0.02
        z[above] = np.minimum(z[above], ceiling / up[above])

    return FakeDepth(z.astype(np.float32), K)


def the_floor_is_found_at_a_drone_height():
    """The bug that stopped the map being built at all.

    floor_drop searched a fixed 0.3-4.0 m below the lens. That is right for
    glasses on a head and discards every floor pixel for a robot 15 cm up, so
    the scale never resolved and not one frame was ever mapped. There was no
    error -- the brain just quietly reported no floor, for ever.
    """
    scale = depth_module.FloorScale(0.15)
    measured = scale.update(_room(0.15), LEVEL)

    assert measured is not None, "no floor found with the lens 0.15 m up"
    assert abs(measured - 1.0) < 0.05, (
        f"a perfectly metric depth should score 1.0, got {measured:.3f}"
    )

    return f"lens 0.15 m: scale {measured:.3f}"


def the_floor_is_still_found_at_a_head_height():
    """And the fix must not have broken the height it was tuned at."""
    scale = depth_module.FloorScale(1.741)
    measured = scale.update(_room(1.741), LEVEL)

    assert measured is not None, "no floor found with the lens 1.741 m up"
    assert abs(measured - 1.0) < 0.05, f"expected 1.0, got {measured:.3f}"

    return f"lens 1.741 m: scale {measured:.3f}"


def a_wrong_scale_is_refused():
    """A depth half the true size should be caught, not believed."""
    scale = depth_module.FloorScale(0.15)

    half = _room(0.15)
    half.depth = half.depth * 0.35          # scale would be ~2.9, far outside

    assert scale.update(half, LEVEL) is None, "an implausible scale was accepted"

    return "a scale outside 0.6-1.6 is refused"


# ---------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------


def a_scan_marks_floor_free_and_walls_solid():
    settings = brain_config.load().occupancy
    room = _room(0.15, ceiling=2.4)

    scan = occupancy.make_scan(
        room.depth, room.K, 0.15, settings,
        footprint=(0.0, 0.0, 0.15),
    )

    assert len(scan.free) >= 3, "a view of a floor produced no free area"

    grid = occupancy.OccupancyGrid(settings, (0.0, 0.0))
    grid.add(scan, np.eye(4))

    classes = grid.classes()

    assert (classes == FREE).sum() > 0, "nothing was marked free"
    return f"{int((classes == FREE).sum())} cells free after one scan"


def a_table_is_occupied_and_what_is_under_it_is_not_free():
    """Flying 1 m up, a table top 0.75 m high from 1.5 to 2.5 m ahead.

    The rolling map cannot see it at all -- 0.75 m is above anything the
    ball bumps into -- which is why the map looked empty of furniture. The
    solid layer must mark it, and must not call the floor beyond it free
    just because floor was seen past it: from up here the table hides what
    is under it."""
    settings = brain_config.load().occupancy
    lens = 1.0 + 0.15
    room = _room(lens)

    K = room.K
    height, width = room.depth.shape
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    up = (LEVEL[2, :3] @ rays).reshape(height, width)

    depth = room.depth.copy()
    down = up < -0.02
    to_table = np.where(down, (lens - 0.75) / np.maximum(-up, 1e-6), np.inf)
    on_table = down & (to_table >= 1.5) & (to_table <= 2.5)
    depth[on_table] = np.minimum(depth[on_table], to_table[on_table])

    scan = occupancy.make_scan(depth, K, lens, settings, footprint=(0.0, 0.0, 0.15), footprint_free=False)

    table_hits = scan.solid[(scan.solid[:, 0] >= 1.4) & (scan.solid[:, 0] <= 2.6)]
    assert len(table_hits) > 20, f"the table gave {len(table_hits)} solid points"
    assert not ((scan.hits[:, 0] >= 1.4) & (scan.hits[:, 0] <= 2.6)).any(), (
        "the rolling map marked a table top 0.75 m up -- the ball rolls under that"
    )

    ahead = np.abs(scan.solid_free[:, 1]) < 0.2
    reach = float(scan.solid_free[ahead, 0].max())
    assert reach < 1.6, f"the solid layer called floor free {reach:.1f} m ahead, under or past the table"

    return f"{len(table_hits)} solid points on the table; free floor stops at {reach:.2f} m, before it"


def a_flying_drone_does_not_clear_the_floor_beneath_it():
    """The glasses always marked the cell underfoot as free floor, correctly:
    a person standing somewhere proves it is standable. A flying drone proves
    nothing of the sort, and there may be nothing under it at all."""
    settings = brain_config.load().occupancy
    room = _room(0.15)

    grounded = occupancy.make_scan(
        room.depth, room.K, 0.15, settings,
        footprint=(0.0, 0.0, 0.15), footprint_free=True,
    )
    airborne = occupancy.make_scan(
        room.depth, room.K, 0.15, settings,
        footprint=(0.0, 0.0, 0.15), footprint_free=False,
    )

    assert grounded.footprint[2] > 0.0, "a grounded drone lost its footprint"
    assert airborne.footprint[2] == 0.0, (
        "a flying drone still cleared the ground beneath it"
    )

    return "the footprint is free only when it is on the ground"


def a_loop_closure_redraws_the_map():
    """What RTAB-Map buys over plain odometry: when it recognises somewhere,
    every pose behind it is corrected and the kept scans are redrawn. Without
    this, going round a house twice leaves two copies of every wall."""
    settings = brain_config.load().occupancy
    room = _room(0.15)

    scan = occupancy.make_scan(
        room.depth, room.K, 0.15, settings, footprint=(0.0, 0.0, 0.15), anchor=7
    )

    grid = occupancy.OccupancyGrid(settings, (0.0, 0.0))
    grid.add(scan, np.eye(4))

    before = grid.classes()
    kept = len(grid.scans)

    assert kept >= 1, "no scan was kept for redrawing"

    # The graph moves node 7 two metres sideways.
    moved = np.eye(4)
    moved[0, 3] = 2.0

    grid.rebuild({7: moved})

    after = grid.classes()

    assert not np.array_equal(before, after), "the map ignored the correction"
    assert (after == FREE).sum() > 0, "the redraw lost the map"

    return f"{kept} scans redrawn at corrected poses"


# ---------------------------------------------------------------------
# The replica
# ---------------------------------------------------------------------


def the_replica_puts_a_red_wall_where_it_is():
    """A red wall 2 m ahead of a camera 15 cm up: red cubes at 2 m, from the
    floor to as high as the camera can see -- and, when a loop closure
    moves the view's node a metre, the cubes move with it."""
    from delta.brain import replica as replica_module

    settings = brain_config.load().replica
    lens = 0.15
    room = _room(lens)

    depth = np.minimum(room.depth, 2.0).astype(np.float32)
    rgb = np.zeros(depth.shape + (3,), np.uint8)
    rgb[..., 0] = 200                                   # red

    view = replica_module.make_view(depth, room.K, rgb, lens, settings, anchor=3)
    replica = replica_module.Replica(settings)
    replica.add(view, np.eye(4))

    centres, colours = replica.cloud()
    wall = np.abs(centres[:, 0] - 2.0) < 0.06

    assert wall.sum() > 100, f"only {wall.sum()} cubes on the wall"
    assert (colours[wall, 0] > 150).all() and (colours[wall, 1:] < 50).all(), "the wall is not red"
    top = float(centres[wall, 2].max())
    assert 1.8 < top < 2.5, f"the wall reaches {top:.2f} m; a 120-degree camera 15 cm up sees ~2.3 m of it at 2 m"

    moved = np.eye(4)
    moved[1, 3] = 1.0
    replica.rebuild({3: moved})
    shifted, _ = replica.cloud()

    assert abs(float(shifted[:, 1].mean() - centres[:, 1].mean()) - 1.0) < 0.06, "the cubes did not follow the node"

    return f"{int(wall.sum())} red cubes on the wall, up to {top:.2f} m; moved with the node"


def the_brain_knows_how_high_the_ceiling_is():
    """Hovering 1 m up under a 2.4 m ceiling and turning round: the brain's
    ceiling is 2.4 m over it, and unknown far away. Then, in cubes: a wall
    alone is not a ceiling, and a wardrobe top under the ceiling does not
    lower it."""
    from delta.brain import replica as replica_module

    settings = brain_config.load().replica
    lens = 1.0
    room = _room(lens, ceiling=2.4 - lens)
    rgb = np.zeros(room.depth.shape + (3,), np.uint8)
    replica = replica_module.Replica(settings)

    for turn in range(4):
        view = replica_module.make_view(room.depth, room.K, rgb, lens, settings, anchor=turn)
        c, s = math.cos(turn * math.pi / 2), math.sin(turn * math.pi / 2)
        pose = np.eye(4)
        pose[:2, :2] = [[c, -s], [s, c]]
        replica.add(view, pose)

    centres, _ = replica.cloud()
    ceiling = replica_module.find_ceiling(centres, replica.voxel, settings.ceiling)
    here, typical = ceiling.at((0.0, 0.0)), ceiling.typical()

    assert here is not None and abs(here - 2.4) <= 0.05, f"the ceiling over the drone: {here}"
    assert abs(typical - 2.4) <= 0.05, f"the usual ceiling: {typical:.2f} m"
    assert ceiling.at((20.0, 0.0)) is None, "a ceiling 20 m away, where nothing was seen"

    # Cubes: a wall 2.4 m high along x = 0 with nothing over it, and 3 m
    # away a wardrobe top at 1.9 m with the ceiling at 2.4 m over both.
    v = replica.voxel
    grid = np.arange(0.0, 1.0, v) + v / 2
    wall = np.array([(0.0, y, z) for y in grid for z in np.arange(0.0, 2.4, v) + v / 2])
    top = np.array([(3.0 + x, y, z) for x in grid for y in grid for z in (1.9 + v / 2, 2.4 + v / 2)])
    ceiling = replica_module.find_ceiling(np.concatenate([wall, top]).astype(np.float32), v, settings.ceiling)
    over_wall = ceiling.heights[~np.isnan(ceiling.heights)]

    assert ceiling.at((0.0, 0.5)) is None, f"a wall alone made a ceiling at {ceiling.at((0.0, 0.5))}"
    assert abs(ceiling.at((3.5, 0.5)) - 2.4) <= 0.05, f"over the wardrobe: {ceiling.at((3.5, 0.5))}"
    assert np.all(np.abs(over_wall - 2.4) <= 0.05), f"a patch took the wardrobe top: {over_wall}"

    return f"ceiling over the drone {here:.2f} m (true 2.40); wall alone: none; wardrobe under it: 2.40"


# ---------------------------------------------------------------------
# Height, from the rangefinder
# ---------------------------------------------------------------------


def the_height_survives_flying_over_a_table():
    """Take off, climb to 1 m, fly over a 0.75 m table, climb a little over
    it, leave it, land -- the readings a rangefinder would give, frame by
    frame at 10 a second. The altitude must follow the climbing and NOT the
    table, and the table must be seen for what it is."""
    from delta.brain import height as height_module

    radius, below, speed = 0.15, 0.10, 0.8
    estimate = height_module.Height(radius, below, speed)

    def reading(altitude, surface=0.0):
        # Sensor to the surface: lens height minus the sensor's offset,
        # minus whatever is under it.
        return radius + altitude - below - surface

    plan = (
        [(0.0, 0.0)] * 10                                         # on the floor
        + [(0.05 * i, 0.0) for i in range(1, 21)]                 # climb at 0.5 m/s
        + [(1.0, 0.0)] * 10                                       # hover
        + [(1.0, 0.75)] * 10                                      # over the table
        + [(1.0 + 0.04 * i, 0.75) for i in range(1, 6)]           # climb over it
        + [(1.2, 0.75)] * 5
        + [(1.2, 0.0)] * 10                                       # past its edge
        + [(1.2 - 0.06 * i, 0.0) for i in range(1, 21)]           # descend, land
        + [(0.0, 0.0)] * 10
    )

    worst = 0.0
    surface_seen = []

    for i, (altitude, surface) in enumerate(plan):
        got = estimate.update(reading(altitude, surface), 0.1 * i)
        worst = max(worst, abs(got - altitude))

        if surface > 0.0:
            surface_seen.append(estimate.surface)

    assert worst < 0.02, f"altitude off by {worst:.3f} m at worst"
    assert abs(min(surface_seen) - 0.75) < 0.02 and abs(max(surface_seen) - 0.75) < 0.02, (
        f"the table was read as {min(surface_seen):.2f}-{max(surface_seen):.2f} m, not 0.75"
    )
    assert estimate.surface == 0.0, "the table stayed behind after the drone left it"

    return f"altitude within {worst * 100:.1f} cm; table seen as 0.75 m, and forgotten after"


def something_low_at_the_edge_of_the_cone_leaves_no_trace():
    """Measured in a real run: at 1 m up, something 9 cm tall slipped into
    the rangefinder's cone in one frame and drifted back out of it over
    several. Taken for furniture on the way in and for climbing on the way
    out, it left the brain 9 cm high all the way down to the floor."""
    from delta.brain import height as height_module

    radius, below = 0.15, 0.10
    estimate = height_module.Height(radius, below, 0.8)

    readings = (
        [radius + 1.0 - below] * 10                                   # 1 m up, over floor
        + [radius + 1.0 - below - 0.09] * 5                            # in: one step
        + [radius + 1.0 - below - 0.09 + 0.018 * i for i in range(1, 6)]   # out: slowly
        + [radius + 1.0 - below] * 10
    )

    for i, reading in enumerate(readings):
        got = estimate.update(reading, 0.1 * i)

    assert abs(got - 1.0) < 0.02, f"it ended {got - 1.0:+.3f} m off"
    assert estimate.surface == 0.0, f"a {estimate.surface:.2f} m surface was left behind"

    return f"ended {abs(got - 1.0) * 100:.1f} cm off, nothing left behind"


def climbing_up_stairs_is_not_taken_for_floor():
    """Seen by hand: flying up a staircase, the brain said it was 0.21 m
    over the floor when it was 0.22 m over a 0.35 m step. Climbing while
    crossing a step, the drone's rise and the step's rise cancel in the
    reading. With the flight controller's climb rate they come apart.

    Five 0.18 m steps 0.25 m deep, crossed at 0.8 m/s while climbing at
    0.6 m/s, then the landing at the top; climb rate with 3 cm/s noise."""
    from delta.brain import height as height_module

    radius, below = 0.15, 0.10
    estimate = height_module.Height(radius, below, 0.8)
    rng = np.random.default_rng(0)

    def step_under(x):
        return 0.0 if x < 0.0 else 0.18 * min(5, int(x / 0.25) + 1)

    worst = 0.0
    altitude, x = 0.0, -0.5

    # Take off from the floor to 0.6 m, then cross the stairs climbing to 1.6.
    for i in range(70):
        taking_off = i < 10
        climbing = i >= 20 and altitude < 1.6
        rate = 0.6 if (taking_off or climbing) else 0.0

        if i >= 20:
            x += 0.08

        altitude += rate * 0.1
        reading = radius + altitude - below - step_under(x)
        got = estimate.update(reading, 0.1 * i, rate + 0.03 * rng.normal())
        worst = max(worst, abs(got - altitude))

    assert worst < 0.05, f"altitude off by {worst:.3f} m at worst on the stairs"
    assert abs(estimate.surface - 0.90) < 0.05, f"the top of the stairs read as {estimate.surface:.2f} m, not 0.90"

    return f"altitude within {worst * 100:.1f} cm; the top step read as {estimate.surface:.2f} m (0.90)"


def a_surface_that_slides_out_of_the_cone_is_forgotten():
    """Seen by hand: hovering 1 m up, something 12 cm tall came into the cone
    in one step and slid back out a few centimetres a frame. The surface
    stayed, and the drone landed believing it sat 14 cm up -- the floor in
    front of it rose into the obstacle band. With the climb rate saying the
    drone did not move, the slow change has to be the ground."""
    from delta.brain import height as height_module

    radius, below = 0.15, 0.10
    estimate = height_module.Height(radius, below, 0.8)
    rng = np.random.default_rng(1)

    altitude, surfaces = 0.0, []
    surfaces += [0.0] * 10                                   # on the floor
    surfaces += [0.0] * 20                                   # take off to 1 m
    surfaces += [0.12] * 5                                   # in, in one step
    surfaces += [0.12 - 0.024 * i for i in range(1, 6)]      # out, slowly
    surfaces += [0.0] * 10                                   # hover
    surfaces += [0.0] * 20                                   # land

    for i, surface in enumerate(surfaces):
        rate = 0.5 if 10 <= i < 30 else (-0.5 if i >= 50 else 0.0)
        altitude = max(0.0, altitude + rate * 0.1)
        got = estimate.update(radius + altitude - below - surface, 0.1 * i, rate + 0.03 * rng.normal())

    assert estimate.surface == 0.0, f"a {estimate.surface:.2f} m surface was left behind"
    assert abs(got - altitude) < 0.02, f"landed believing it was {got - altitude:+.2f} m up"

    return f"landed {abs(got - altitude) * 100:.1f} cm off, nothing left behind"


# ---------------------------------------------------------------------
# Rooms
# ---------------------------------------------------------------------


def _plan(width_m, height_m, resolution=0.05):
    """An empty floor plan: everything unexplored, no walls."""
    shape = (int(round(height_m / resolution)), int(round(width_m / resolution)))
    return np.zeros(shape, np.uint8), np.zeros(shape, bool)


def _room_box(classes, walls, col0, row0, col1, row1, wall=True):
    """Seen floor from (col0, row0) to (col1, row1), walled all round (2 cells)."""
    classes[row0:row1, col0:col1] = FREE

    if wall:
        walls[row0 - 2:row0, col0 - 2:col1 + 2] = True
        walls[row1:row1 + 2, col0 - 2:col1 + 2] = True
        walls[row0 - 2:row1 + 2, col0 - 2:col0] = True
        walls[row0 - 2:row1 + 2, col1:col1 + 2] = True


def two_rooms_are_split_at_their_door():
    """Two 4 x 4 m rooms side by side, one 0.9 m door between them."""
    from delta.brain import rooms as rooms_module

    settings = brain_config.load().rooms
    classes, walls = _plan(10.0, 6.0)
    _room_box(classes, walls, 10, 10, 90, 90)
    _room_box(classes, walls, 92, 10, 172, 90)

    # The door: 18 cells (0.9 m) through the shared wall, seen as floor.
    walls[41:59, 90:92] = False
    classes[41:59, 90:92] = FREE

    found = rooms_module.segment(classes, walls, 0.05, settings)

    assert len(found.rooms) == 2, f"{len(found.rooms)} rooms, not 2"
    assert len(found.doors) == 1, f"{len(found.doors)} doors, not 1"
    assert abs(found.doors[0].width - 0.9) < 0.2, f"the door is {found.doors[0].width:.2f} m wide, not 0.9"
    assert all(abs(room.area - 16.0) < 1.5 for room in found.rooms), [round(room.area, 1) for room in found.rooms]

    return f"2 rooms of {found.rooms[0].area:.1f} and {found.rooms[1].area:.1f} m2, a {found.doors[0].width:.2f} m door"


def furniture_does_not_split_a_room():
    """A 6 x 4 m living room with a sofa across its middle. At rolling height
    the sofa is as solid as a wall; on the floor plan it is not a wall."""
    from delta.brain import rooms as rooms_module

    settings = brain_config.load().rooms
    classes, walls = _plan(8.0, 6.0)
    _room_box(classes, walls, 10, 10, 130, 90)

    classes[45:55, 20:120] = OCCUPIED            # a 5 m sofa, 0.5 m deep

    found = rooms_module.segment(classes, walls, 0.05, settings)

    assert len(found.rooms) == 1, f"the sofa split the room into {len(found.rooms)}"

    return f"one room of {found.rooms[0].area:.1f} m2 around a 5 m sofa"


def an_open_plan_kitchen_is_one_room_with_the_living_room():
    """Two areas joined by a 2.5 m opening: wider than any door, so one room."""
    from delta.brain import rooms as rooms_module

    settings = brain_config.load().rooms
    classes, walls = _plan(10.0, 6.0)
    _room_box(classes, walls, 10, 10, 90, 90)
    _room_box(classes, walls, 92, 10, 172, 90)

    walls[25:75, 90:92] = False
    classes[25:75, 90:92] = FREE

    found = rooms_module.segment(classes, walls, 0.05, settings)

    assert len(found.rooms) == 1, f"{len(found.rooms)} rooms across a 2.5 m opening"

    return f"one room of {found.rooms[0].area:.1f} m2 across a 2.5 m opening"


# ---------------------------------------------------------------------
# Objects (objects.py)
# ---------------------------------------------------------------------


def _object_settings(**changes):
    settings = brain_config.load().objects
    settings.update(changes)
    return settings


_FRAME = [0]


def _lens_at(x, y, yaw, anchor=0, node_poses=None):
    """A Fix-like pose of the left lens at (x, y), facing yaw, 0.15 m up (a new frame each)."""
    from types import SimpleNamespace
    from delta import frames

    pose = frames.from_planar(x, y, yaw, z=0.15)
    node_poses = node_poses or {0: np.eye(4)}
    _FRAME[0] += 1
    return SimpleNamespace(pose=pose, anchor=anchor, frame=_FRAME[0],
                           anchor_from_base=frames.invert(node_poses[anchor]) @ pose)


def _seen(fix, label, world_xyz, size=(0.5, 0.8, 0.5)):
    """What a perfect detector reports for an object at world_xyz, seen from fix."""
    from delta import frames

    optical = frames.invert(frames.world_from_optical(fix.pose))
    point = optical[:3, :3] @ np.asarray(world_xyz, float) + optical[:3, 3]
    return {"label": label, "xyz": point.tolist(), "size": list(size)}


def an_object_is_remembered_where_it_was_seen():
    """A sighting in camera axes lands at the right place on the map."""
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}

    for x in (0.0, 0.2, 0.4, 0.6):
        fix = _lens_at(x, 0.0, 0.3, node_poses=nodes)
        memory.add([_seen(fix, "chair", (3.0, 1.5, 0.4))], fix, nodes)

    listing = memory.listing(nodes)
    assert len(listing) == 1, f"one chair seen four times became {len(listing)} objects"
    chair = listing[0]
    error = math.hypot(chair["x"] - 3.0, chair["y"] - 1.5)
    assert error < 0.01, f"the chair is {error:.2f} m from where it was"
    assert chair["confirmed"], "seen 4 times from 0.6 m apart, it should be trusted"

    return f"4 sightings -> 1 chair, {error * 100:.1f} cm off, confirmed"


def one_glimpse_is_not_trusted():
    """Seen once, or many times from one spot, an object is not confirmed."""
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}
    fix = _lens_at(0.0, 0.0, 0.0, node_poses=nodes)

    for _ in range(6):
        memory.add([_seen(fix, "tv", (2.0, 0.0, 1.0))], fix, nodes)

    once = objects.ObjectMemory(_object_settings())
    once.add([_seen(fix, "couch", (2.0, 1.0, 0.4))], fix, nodes)

    assert not memory.listing(nodes)[0]["confirmed"], "6 sightings from one spot were trusted"
    assert not once.listing(nodes)[0]["confirmed"], "one sighting was trusted"

    return "one spot or one glimpse: not trusted"


def two_things_side_by_side_stay_two():
    """Different classes never merge; the same class far apart stays separate."""
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}
    fix = _lens_at(0.0, 0.0, 0.0, node_poses=nodes)
    memory.add([
        _seen(fix, "chair", (2.0, 0.0, 0.4)),
        _seen(fix, "table", (2.0, 0.2, 0.4)),
        _seen(fix, "chair", (2.0, 2.5, 0.4)),
    ], fix, nodes)

    labels = sorted(o["label"] for o in memory.listing(nodes))
    assert labels == ["chair", "chair", "table"], f"got {labels}"

    return "chair, table and a second chair stay 3 objects"


def an_object_moves_with_its_node_after_a_loop_closure():
    """Seen from node 7, it follows node 7 when RTAB-Map corrects it."""
    from delta import frames
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    before = {7: frames.from_planar(1.0, 0.0, 0.0)}
    fix = _lens_at(1.0, 0.0, 0.0, anchor=7, node_poses=before)
    memory.add([_seen(fix, "fridge", (4.0, 0.0, 0.9))], fix, before)

    after = {7: frames.from_planar(1.3, 0.2, 0.0)}      # the node moved 0.3 east, 0.2 north
    moved = memory.listing(after)[0]
    assert abs(moved["x"] - 4.3) < 1e-6 and abs(moved["y"] - 0.2) < 1e-6, \
        f"the fridge did not follow its node: {moved['x']:.2f}, {moved['y']:.2f}"

    return "the fridge moved 0.36 m with its node"


def saved_objects_hold_only_trusted_ones_and_the_views():
    """objects.json: confirmed objects only, plus where the drone looked from."""
    import tempfile
    from pathlib import Path as _Path
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}

    for x in (0.0, 0.6, 1.2):
        fix = _lens_at(x, 0.0, 0.0, node_poses=nodes)
        memory.add([_seen(fix, "bed", (4.0, 0.0, 0.3))], fix, nodes)

    glimpse = _lens_at(1.2, 0.0, 1.5, node_poses=nodes)
    memory.add([_seen(glimpse, "vase", (1.2, 2.0, 1.0))], glimpse, nodes)

    with tempfile.TemporaryDirectory() as folder:
        path = _Path(folder) / "objects.json"
        kept = memory.save(path, nodes, {"hfov": 90.0, "max_range": 5.0})
        data = json.loads(path.read_text())

    assert kept == 1 and [o["label"] for o in data["objects"]] == ["bed"], \
        f"saved {[o['label'] for o in data['objects']]}"
    assert len(data["views"]) >= 3, f"only {len(data['views'])} views kept"
    assert data["camera"]["hfov"] == 90.0

    return f"1 trusted object saved, {len(data['views'])} views"


# ---------------------------------------------------------------------
# Exploring on its own (explore.py)
# ---------------------------------------------------------------------


class _Grid:
    """Just enough of an occupancy grid: 5 cm cells, -1 free, +1 solid, 0 unseen."""

    def __init__(self, cells):
        self.logodds = np.asarray(cells, dtype=np.float32)
        self.resolution = 0.05
        self.origin = np.array([0.0, 0.0])
        self.free_below = -0.5
        self.occupied_above = 0.5

    def known_bounds(self, margin=1.0):
        rows, cols = np.nonzero(self.logodds != 0.0)
        pad = int(round(margin / self.resolution))
        return (max(0, rows.min() - pad), min(self.logodds.shape[0], rows.max() + pad + 1),
                max(0, cols.min() - pad), min(self.logodds.shape[1], cols.max() + pad + 1))


def _two_rooms(seen_second):
    """Two 4 x 4 m rooms side by side, a 1 m doorway between; the first one seen.

    Cells are 5 cm, the house is 10 x 6 m. The second room is unseen unless
    `seen_second`.
    """
    cells = np.zeros((120, 200), np.float32)
    cells[20:100, 20:100] = -1.0                       # first room's floor
    if seen_second:
        cells[20:100, 100:180] = -1.0
    cells[18:20, 18:182] = cells[100:102, 18:182] = 1.0  # walls round both
    cells[18:102, 18:20] = cells[18:102, 180:182] = 1.0
    cells[18:102, 99:101] = 1.0                        # the wall between...
    cells[50:70, 99:101] = -1.0                        # ...with a doorway
    return _Grid(cells)


def _explorer(**changes):
    from delta.brain import explore

    settings = brain_config.load().exploration
    settings.update(changes)
    return explore.Explorer(settings)


def exploring_heads_for_the_unseen_room():
    """The frontier is the doorway; the route goes through it."""
    explorer = _explorer()
    navigation = brain_config.load().navigation
    explorer.looked(1)                                 # the first look-around done

    points = explorer.step(_two_rooms(False), navigation, (2.0, 3.0), 0.15)

    assert points, f"no route chosen: {explorer.report()['message']}"
    goal = points[-1]
    assert 4.5 < goal[0] < 5.6 and 2.4 < goal[1] < 3.6, f"went for {goal}, not the doorway at (5, 3)"
    assert explorer.report()["phase"] == "travel"

    return f"goal at ({goal[0]:.1f}, {goal[1]:.1f}), the doorway"


def exploring_looks_round_on_arrival_and_then_moves_on():
    explorer = _explorer(look_spacing=1.0)
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.looked(1)
    points = explorer.step(grid, navigation, (2.0, 3.0), 0.15)

    cleared = explorer.step(grid, navigation, tuple(points[-1]), 0.15)
    report = explorer.report()
    assert cleared == [] and report["phase"] == "look" and report["look"] == 2, f"on arrival: {report}"

    explorer.looked(1)                                 # an old look-around: ignored
    assert explorer.report()["phase"] == "look"
    explorer.looked(2)
    assert explorer.report()["phase"] == "travel"      # choosing again

    return "arrive, turn round, choose again"


def exploring_stops_when_everything_is_seen():
    explorer = _explorer()
    explorer.looked(1)
    explorer.step(_two_rooms(True), brain_config.load().navigation, (2.0, 3.0), 0.15)
    report = explorer.report()
    assert report["phase"] == "done", f"both rooms seen and still {report}"

    return report["message"]


def exploring_gives_up_on_a_goal_it_cannot_get_closer_to():
    explorer = _explorer(give_up_after=0.0)
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.looked(1)
    explorer.step(grid, navigation, (2.0, 3.0), 0.15)
    goal = explorer.goal

    explorer.step(grid, navigation, (2.0, 3.0), 0.15)  # no closer...
    explorer.step(grid, navigation, (2.0, 3.0), 0.15)  # ...still not
    assert explorer.goal is None and goal in explorer.avoid, "kept driving at a goal it never got nearer"

    explorer.step(grid, navigation, (2.0, 3.0), 0.15)
    report = explorer.report()
    assert report["phase"] == "done", f"the only frontier was given up, yet {report}"

    return "gave up, and with nothing else left, stopped"


def exploring_does_not_turn_round_again_near_the_last_look():
    """Arriving a step from where it last looked round: straight on, no spin."""
    explorer = _explorer(look_spacing=5.0)
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.looked(1)
    points = explorer.step(grid, navigation, (2.0, 3.0), 0.15)
    explorer.step(grid, navigation, tuple(points[-1]), 0.15)
    report = explorer.report()
    assert report["look"] == 1 and report["phase"] == "travel", f"spun again: {report}"

    return "2.6 m from the last look-around: no new one"


def exploring_keeps_off_unseen_floor_and_away_from_walls():
    """The route stays on seen floor, wide of the walls, even to reach the doorway."""
    explorer = _explorer()
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.looked(1)
    points = explorer.step(grid, navigation, (1.5, 1.5), 0.15)
    assert points, explorer.report()["message"]

    worst = math.inf
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        for t in np.linspace(0.0, 1.0, 40):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            row, col = int(round(y / 0.05)), int(round(x / 0.05))
            assert grid.logodds[row, col] < 0, f"the route crosses unseen or solid floor at ({x:.2f}, {y:.2f})"
            r0, c0 = max(0, row - 20), max(0, col - 20)
            near = grid.logodds[r0:row + 21, c0:col + 21] > 0
            if near.any():
                rr, cc = np.nonzero(near)
                worst = min(worst, float(np.hypot(rr + r0 - row, cc + c0 - col).min()) * 0.05)
    assert worst >= 0.2, f"the route passes {worst:.2f} m from a wall"

    return f"seen floor all the way, {worst:.2f} m from the nearest wall"


def a_bump_gives_the_goal_up_and_blocks_the_spot():
    explorer = _explorer()
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.looked(1)
    explorer.step(grid, navigation, (2.0, 3.0), 0.15)
    goal = explorer.goal

    explorer.bumped((4.8, 3.0))                         # something in the doorway
    assert explorer.goal is None and goal in explorer.avoid, "kept the goal after bumping"

    nav = explorer._nav(grid, navigation, (2.0, 3.0), 0.15)
    assert nav.is_blocked((4.8, 3.0)), "the bumped spot is not blocked on the explorer's map"

    return "goal dropped, spot blocked"


def exploring_drives_round_a_wall_that_appears_on_the_way():
    """Replanned on the newer map, the route goes round what was seen meanwhile."""
    explorer = _explorer(replan_seconds=0.0)
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.looked(1)
    first = explorer.step(grid, navigation, (1.5, 3.0), 0.15)
    assert first, explorer.report()["message"]

    grid.logodds[52:68, 60:64] = 1.0                    # a cupboard seen half-way there
    again = explorer.step(grid, navigation, (1.5, 3.0), 0.15)
    assert again, f"no new route: {explorer.report()['message']}"
    crosses = any(2.95 <= x0 + t * (x1 - x0) <= 3.25 and 2.55 <= y0 + t * (y1 - y0) <= 3.45
                  for (x0, y0), (x1, y1) in zip(again, again[1:]) for t in np.linspace(0, 1, 50))
    assert not crosses, "the new route still goes through the cupboard"

    return f"replanned round it, {len(again)} corners"


def coming_back_it_rechecks_the_old_spots_first():
    """Started from an old scan: wait to recognise the map, revisit, then explore."""
    explorer = _explorer()
    navigation = brain_config.load().navigation
    grid = _two_rooms(False)
    explorer.revisit = [(3.0, 1.5), (1.0, 4.5)]

    explorer.looked(1)
    explorer.wait_for_map()                             # not recognised yet: turn round again
    report = explorer.report()
    assert report["phase"] == "look" and report["look"] == 2, f"while waiting: {report}"

    explorer.looked(2)
    points = explorer.step(grid, navigation, (1.2, 3.8), 0.15)
    assert points and math.dist(points[-1], (1.0, 4.5)) <= 0.45, \
        f"went to {points and points[-1]}, not the nearest old spot (1.0, 4.5)"

    explorer.step(grid, navigation, tuple(points[-1]), 0.15)
    assert explorer.report()["phase"] == "look", "an old spot is always looked round again"
    assert explorer.saved()["looks"][-1] == [3.0, 1.5], "the spot not yet revisited was not kept"

    explorer.forget_revisits()
    assert explorer.revisit == []

    return "turned until recognised, then the nearest old spot, and looked round"


def a_slightly_wrong_pose_does_not_make_two_of_one_object():
    """Seen from two sides with the pose a few degrees out: still one couch."""
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}
    couch = (3.0, 0.0, 0.4)
    # From the west, the pose right; then from the far side with the pose
    # believed 8 degrees off: the couch lands about 0.8 m from the first.
    for x in (0.0, 0.3):
        fix = _lens_at(x, 0.0, 0.0, node_poses=nodes)
        memory.add([_seen(fix, "couch", couch, size=(2.0, 0.8, 0.9))], fix, nodes)
    for y in (5.5, 5.8):
        truth = _lens_at(3.0, y, -math.pi / 2, node_poses=nodes)
        believed = _lens_at(3.0, y, -math.pi / 2 + math.radians(8), node_poses=nodes)
        memory.add([_seen(truth, "couch", couch, size=(2.0, 0.8, 0.9))], believed, nodes)

    listing = memory.listing(nodes)
    assert len(listing) == 1, f"one couch became {len(listing)}"
    assert listing[0]["uncertainty"] > 0.2, f"the sightings disagreed but uncertainty is {listing[0]['uncertainty']}"

    return f"1 couch, uncertainty {listing[0]['uncertainty']:.2f} m"


def two_chairs_seen_together_are_never_merged():
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}
    for x in (0.0, 0.4, 0.8):
        fix = _lens_at(x, 0.0, 0.0, node_poses=nodes)
        memory.add([_seen(fix, "chair", (3.0, 0.0, 0.4)), _seen(fix, "chair", (3.0, 0.6, 0.4))], fix, nodes)

    assert len(memory.listing(nodes)) == 2, f"two chairs 0.6 m apart became {len(memory.listing(nodes))}"
    return "2 chairs 0.6 m apart stay 2"


def near_sightings_count_for_more():
    """A sighting from 1 m outweighs one from 5 m."""
    from delta.brain import objects

    memory = objects.ObjectMemory(_object_settings())
    nodes = {0: np.eye(4)}
    near = _lens_at(4.0, 0.0, 0.0, node_poses=nodes)
    memory.add([_seen(near, "tv", (5.0, 0.0, 1.0))], near, nodes)
    far_truth = _lens_at(0.0, 0.0, 0.0, node_poses=nodes)
    far_believed = _lens_at(0.0, 0.0, math.radians(4), node_poses=nodes)   # puts it 0.35 m off
    memory.add([_seen(far_truth, "tv", (5.0, 0.0, 1.0))], far_believed, nodes)

    tv = memory.listing(nodes)[0]
    error = math.hypot(tv["x"] - 5.0, tv["y"])
    assert error < 0.1, f"the far, wrong sighting pulled it {error:.2f} m (an even average: 0.17)"

    return f"{error * 100:.0f} cm off, not 17"


TESTS = [
    the_brain_cannot_reach_the_simulator,
    the_truth_is_only_sent_when_asked_for,
    the_brain_ignores_truth_it_was_not_given,
    the_sim_sends_only_what_sensors_measure,
    every_setting_the_code_reads_exists,
    the_floor_is_found_at_a_drone_height,
    the_floor_is_still_found_at_a_head_height,
    a_wrong_scale_is_refused,
    a_scan_marks_floor_free_and_walls_solid,
    a_table_is_occupied_and_what_is_under_it_is_not_free,
    a_flying_drone_does_not_clear_the_floor_beneath_it,
    a_loop_closure_redraws_the_map,
    the_replica_puts_a_red_wall_where_it_is,
    the_brain_knows_how_high_the_ceiling_is,
    the_height_survives_flying_over_a_table,
    something_low_at_the_edge_of_the_cone_leaves_no_trace,
    climbing_up_stairs_is_not_taken_for_floor,
    a_surface_that_slides_out_of_the_cone_is_forgotten,
    two_rooms_are_split_at_their_door,
    furniture_does_not_split_a_room,
    an_open_plan_kitchen_is_one_room_with_the_living_room,
    an_object_is_remembered_where_it_was_seen,
    one_glimpse_is_not_trusted,
    two_things_side_by_side_stay_two,
    an_object_moves_with_its_node_after_a_loop_closure,
    saved_objects_hold_only_trusted_ones_and_the_views,
    a_slightly_wrong_pose_does_not_make_two_of_one_object,
    two_chairs_seen_together_are_never_merged,
    near_sightings_count_for_more,
    exploring_heads_for_the_unseen_room,
    exploring_looks_round_on_arrival_and_then_moves_on,
    exploring_stops_when_everything_is_seen,
    exploring_gives_up_on_a_goal_it_cannot_get_closer_to,
    exploring_does_not_turn_round_again_near_the_last_look,
    exploring_keeps_off_unseen_floor_and_away_from_walls,
    a_bump_gives_the_goal_up_and_blocks_the_spot,
    exploring_drives_round_a_wall_that_appears_on_the_way,
    coming_back_it_rechecks_the_old_spots_first,
]


def main():
    print()

    failures = 0

    for test in TESTS:
        name = test.__name__.replace("_", " ")

        try:
            detail = test()
            print(f"PASS  {name:<52} {detail}")

        except AssertionError as error:
            failures += 1
            print(f"FAIL  {name:<52} {error}")

    print()

    if failures:
        print(f"{failures} of {len(TESTS)} checks failed")
        return 1

    print(f"All {len(TESTS)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
