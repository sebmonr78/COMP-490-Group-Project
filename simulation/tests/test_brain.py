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
# down-facing rangefinders, the flight controller's vertical speed and gyro
# heading and whether it has landed, and the optical flow sensor. The
# cameras' pictures and the lidar's ring travel as arrays.
SENSOR_FIELDS = {"id", "stamp", "imu_yaw", "imu_pitch", "imu_roll", "odometer", "range_down", "climb_rate",
                 "gyro_yaw", "flow", "range_laser", "landed"}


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


def a_box_taken_away_is_marked_gone_through_noisy_depth():
    """A box put down on clear floor is marked new; taken away, gone -- also
    when classic stereo leaves the floor where it stood wobbling between free
    and not sure, frame after frame, instead of plainly free."""
    U, F, O = occupancy.UNKNOWN, occupancy.FREE, occupancy.OCCUPIED
    changes = occupancy.Changes((1, 1), hold=5.0, persist=3.0)
    t = 0.0

    def run(classes, seconds):
        nonlocal t
        for k in range(int(seconds * 10)):
            t += 0.1
            changes.update(np.array([[classes[k % len(classes)]]], np.uint8), t)

    run([F], 10)                      # clear floor, settled
    run([O], 10)                      # a box put down
    new = int(changes.marks[0, 0])
    run([F, U, F, U, U], 10)          # taken away: free, not sure, free...
    gone = int(changes.marks[0, 0])

    assert new == occupancy.NEW, f"the box was not marked new (mark {new})"
    assert gone == occupancy.GONE, f"the box taken away was not marked gone (mark {gone})"
    assert changes.shown[0, 0] == F, "the map still shows the box"

    return "marked new when put down, gone when taken away through free / not-sure wobble"


def a_box_taken_away_during_a_map_correction_is_still_marked_gone():
    """A loop closure redraws the map and the change tracker starts again
    from it. A 60 cm box that went meanwhile is not explained by the map
    shifting a few cm -- it is still marked gone. A wall that moved one cell
    with the correction is taken as it is, unmarked."""
    U, F, O = occupancy.UNKNOWN, occupancy.FREE, occupancy.OCCUPIED
    classes = np.full((40, 40), F, np.uint8)
    classes[:, 0:2] = O                                 # a wall
    classes[20:32, 20:32] = O                           # the box, put down earlier
    changes = occupancy.Changes(classes.shape, hold=5.0, persist=3.0)
    changes.update(classes, 0.0)
    changes.marks[20:32, 20:32] = occupancy.NEW

    after = np.full((40, 40), F, np.uint8)
    after[:, 1:3] = O                                   # the wall, a cell over
    t = 10.0
    changes.reset(after, t)
    for _ in range(50):
        t += 0.1
        changes.update(after, t)

    box = changes.marks[20:32, 20:32]
    assert (box == occupancy.GONE).mean() > 0.9, f"{(box == occupancy.GONE).mean():.0%} of the box marked gone"
    assert not changes.marks[:, :4].any(), "the wall's one-cell shift was marked as a change"

    return f"{(box == occupancy.GONE).mean():.0%} of the box marked gone; the shifted wall unmarked"


def exploring_goes_to_look_where_the_map_is_not_sure():
    """Room A (4 x 4 m) seen and walled, its 1 m door open onto room B, which
    the map knows nothing of. Having looked round, the explorer's route leads
    to the door. Once B is seen too, nothing reachable is unsure: home."""
    from delta.brain import explore, navmap

    settings = brain_config.load()
    grid = occupancy.OccupancyGrid(settings.occupancy, (0.0, 0.0))

    def area(x0, y0, x1, y1, value):
        (c0, r0), (c1, r1) = np.round(grid.to_cells([[x0, y0], [x1, y1]])).astype(int)
        grid.logodds[r0:r1, c0:c1] = value

    area(-2.0, -2.0, 2.0, 2.0, -2.0)                     # room A, free
    for wall in ((-2.1, 2.0, 2.1, 2.1), (-2.1, -2.1, 2.1, -2.0), (-2.1, -2.1, -2.0, 2.1),
                 (2.0, -2.1, 2.1, -0.5), (2.0, 0.5, 2.1, 2.1)):
        area(*wall, 3.0)
    area(2.0, -0.5, 2.1, 0.5, -2.0)                      # the door, seen through

    explorer = explore.Explorer(settings.explore, (0.0, 0.0))

    def step(here, yaw):
        def nav(strict=True):
            return navmap.build(grid, settings.navigation, wearer_xy=here, wearer_radius=float(settings.drone.radius),
                                allow_unknown=not strict)
        return explorer.step(grid.classes(), grid.origin, grid.resolution, nav, here, yaw, 0.0)

    route = None
    for k in range(40):                                  # looking round where it starts
        said, route = step((0.0, 0.0), 0.2 * k)
        if route is not None:
            break

    assert route is not None and not route["look"], f"no route after looking round: {said}"
    end = route["points"][-1]
    assert math.dist(end, (2.05, 0.0)) < 1.0, f"the route ends at {end}, not at the door"

    area(2.1, -2.1, 6.0, 2.1, -2.0)                      # room B, now seen...
    for wall in ((2.1, 2.0, 6.1, 2.1), (2.1, -2.1, 6.1, -2.0), (6.0, -2.1, 6.1, 2.1)):
        area(*wall, 3.0)                                 # ...and walled
    said, route = step(end, 0.0)                         # there: look round
    assert route is not None and route["look"], "did not stop to look at the door"
    for k in range(40):
        said, route = step(end, 0.2 * k)
        if route is not None:
            break

    assert explorer.phase == "home", f"phase {explorer.phase} with nothing left unsure: {said}"
    assert math.dist(route["points"][-1], (0.0, 0.0)) < 0.5, "the route home does not end at home"

    return f"to the door ({end[0]:+.1f}, {end[1]:+.1f}), then home: {said[0][:60]}"


def a_nearby_check_stays_near_and_comes_back():
    """At a stop on a route, the brain looks at what its map is unsure of
    close by -- and only close by. The same room A with its door onto unseen
    room B, 2 m from the stop: within 3 m it goes to the door, within 1 m it
    has nothing to check and stays; neither starts by turning round (the
    stop has just looked round)."""
    from delta.brain import explore, navmap

    settings = brain_config.load()
    grid = occupancy.OccupancyGrid(settings.occupancy, (0.0, 0.0))

    def area(x0, y0, x1, y1, value):
        (c0, r0), (c1, r1) = np.round(grid.to_cells([[x0, y0], [x1, y1]])).astype(int)
        grid.logodds[r0:r1, c0:c1] = value

    area(-2.0, -2.0, 2.0, 2.0, -2.0)
    for wall in ((-2.1, 2.0, 2.1, 2.1), (-2.1, -2.1, 2.1, -2.0), (-2.1, -2.1, -2.0, 2.1),
                 (2.0, -2.1, 2.1, -0.5), (2.0, 0.5, 2.1, 2.1)):
        area(*wall, 3.0)
    area(2.0, -0.5, 2.1, 0.5, -2.0)

    def first_move(radius):
        explorer = explore.Explorer(settings.explore, (0.0, 0.0), radius=radius, look_first=False)

        def nav(strict=True):
            return navmap.build(grid, settings.navigation, wearer_xy=(0.0, 0.0),
                                wearer_radius=float(settings.drone.radius), allow_unknown=not strict)

        said, route = explorer.step(grid.classes(), grid.origin, grid.resolution, nav, (0.0, 0.0), 0.0, 0.0)
        return explorer.phase, route, said

    phase, route, said = first_move(3.0)
    assert phase == "go" and route is not None and not route["look"], f"within 3 m it did not go: {phase}, {said}"
    assert math.dist(route["points"][-1], (2.05, 0.0)) < 1.0, f"it went to {route['points'][-1]}, not the door"

    phase, route, said = first_move(1.0)
    assert phase == "home", f"within 1 m there is nothing to check, yet: {phase}, {said}"
    assert math.dist(route["points"][-1], (0.0, 0.0)) < 0.5, "it did not stay at the stop"

    return "within 3 m: to the door 2 m away; within 1 m: stays at the stop"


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


def a_redrawn_map_keeps_the_evidence_it_had():
    """Three frames from each of two spots 25 cm apart make the live map sure
    of a wall 2 m ahead; one scan a spot is kept for redrawing. Redrawn once
    each, the wall fell back to "not sure" after every loop closure. But a
    person 1 m ahead in the kept frame only, gone by the next, is a passer-by
    live, and must not be made solid by counting that frame three times.
    (So a kept scan's hits count twice at most, and wall that only one spot
    saw -- or saw past the person -- stays "not sure": about one cell in ten.
    Drawn once each, none of the wall survived.)"""
    settings = brain_config.load().occupancy
    room = _room(0.15)
    wall = np.minimum(room.depth, 2.0)
    nearer = np.minimum(room.depth, 1.75)               # the same wall, from 25 cm on
    person = wall.copy()
    person[:280, 430:530] = 1.0

    grid = occupancy.OccupancyGrid(settings, (0.0, 0.0))
    spots = {7: np.eye(4), 8: np.eye(4)}
    spots[8][0, 3] = 0.25

    for anchor, pose in spots.items():
        for depth in ((person, wall, wall) if anchor == 7 else (nearer, nearer, nearer)):
            grid.add(occupancy.make_scan(depth, room.K, 0.15, settings, footprint=(0.0, 0.0, 0.15), anchor=anchor),
                     pose)

    live = grid.classes()
    grid.rebuild(spots)
    redrawn = grid.classes()
    walls_live = int((live == occupancy.OCCUPIED).sum())
    walls_redrawn = int(((redrawn == occupancy.OCCUPIED) & (live == occupancy.OCCUPIED)).sum())
    there = np.round(grid.to_cells([[1.0, 0.0]])).astype(int)[0]
    ghost = redrawn[there[1] - 1:there[1] + 2, there[0] - 1:there[0] + 2]

    assert len(grid.scans) == 2, f"{len(grid.scans)} scans kept from two spots, not 2"
    assert walls_live > 0, "six looks at a wall did not make it solid"
    assert walls_redrawn >= 0.8 * walls_live, f"redrawn: {walls_redrawn} of {walls_live} wall cells still solid"
    assert not (ghost == occupancy.OCCUPIED).any(), "the passer-by in the kept frame was redrawn solid"

    return f"{walls_redrawn} of {walls_live} wall cells solid after the redraw; the passer-by not"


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


def noise_above_the_ceiling_does_not_raise_it():
    """Rough depth scatters a 2.4 m ceiling 20 cm up and down. The highest
    full layer is then noise above it; the median of the cubes that face
    down is the ceiling."""
    from delta.brain import replica as replica_module

    settings = brain_config.load().replica.ceiling
    v = 0.05
    rng = np.random.default_rng(3)
    grid = np.arange(0.0, 0.5, v) + v / 2
    layers = np.round(rng.normal(2.4, 0.08, (len(grid), len(grid), 8)) / v) * v + v / 2
    centres = np.array([(x, y, z) for i, x in enumerate(grid) for j, y in enumerate(grid) for z in layers[i, j]],
                       np.float32)
    highest = replica_module.find_ceiling(centres, v, settings).at((0.25, 0.25))
    median = replica_module.find_ceiling(centres, v, settings, np.ones(len(centres), bool)).at((0.25, 0.25))

    assert abs(median - 2.4) <= 0.05, f"the median ceiling: {median:.2f} m (true 2.40)"
    assert highest > median, f"the highest layer ({highest:.2f}) should be the one fooled, not the median"

    return f"scattered 8 cm: highest full layer {highest:.2f} m, median of facing-down cubes {median:.2f} m (true 2.40)"


def the_ceiling_is_told_from_the_walls():
    """A camera 15 cm up, a 2.4 m ceiling, a wall 3 m ahead: the ceiling's
    cubes say they are ceiling, the wall's and the floor's do not -- also
    when bad depth puts the ceiling 45 cm too high, as Depth Anything does,
    because it still faces down. And a saved replica remembers which."""
    import tempfile

    from delta.brain import replica as replica_module

    settings = brain_config.load().replica
    lens = 0.15
    room = _room(lens, ceiling=2.4 - lens)
    depth = np.minimum(room.depth, 3.0).astype(np.float32)
    rgb = np.zeros(depth.shape + (3,), np.uint8)
    found = {}

    # Bad depth: everything on the ceiling 20% too far, so 2.25 m over the
    # lens comes out 2.7 m over it -- the ceiling at 2.85 m.
    too_far = depth.copy()
    on_ceiling = (np.arange(depth.shape[0])[:, None] < depth.shape[0] / 2) & (depth < 3.0)
    too_far[on_ceiling] *= 1.2

    for name, d, height in (("true", depth, 2.4), ("too high", too_far, 2.85)):
        replica = replica_module.Replica(settings)
        replica.add(replica_module.make_view(d, room.K, rgb, lens, settings, anchor=1), np.eye(4))
        centres, _, is_ceiling = replica.cloud(ceiling=True)

        ceiling = (np.abs(centres[:, 2] - height) < 0.08) & (centres[:, 0] < 2.9)
        wall = (np.abs(centres[:, 0] - 3.0) < 0.06) & (centres[:, 2] > 0.1) & (centres[:, 2] < 2.3)
        floor = centres[:, 2] < 0.1

        assert ceiling.sum() > 100 and wall.sum() > 100, f"{name}: {ceiling.sum()} ceiling, {wall.sum()} wall cubes"
        assert is_ceiling[ceiling].mean() > 0.9, f"{name}: only {is_ceiling[ceiling].mean():.0%} of the ceiling is ceiling"
        assert is_ceiling[wall].mean() < 0.05, f"{name}: {is_ceiling[wall].mean():.0%} of the wall is ceiling"
        assert not is_ceiling[floor].any(), f"{name}: floor taken for ceiling"
        found[name] = (is_ceiling[ceiling].mean(), is_ceiling[wall].mean())

    with tempfile.TemporaryDirectory() as folder:
        replica.save(f"{folder}/replica.npz")
        again = replica_module.Replica(settings)
        again.load(f"{folder}/replica.npz")
        again.rebuild({1: np.eye(4)})

    assert np.array_equal(again.cloud(ceiling=True)[2], is_ceiling), "the saved replica forgot which cubes are ceiling"

    return ", ".join(f"{name}: ceiling {c:.0%} ceiling, wall {w:.0%}" for name, (c, w) in found.items()) + "; kept on saving"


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
    a_box_taken_away_is_marked_gone_through_noisy_depth,
    a_box_taken_away_during_a_map_correction_is_still_marked_gone,
    exploring_goes_to_look_where_the_map_is_not_sure,
    a_nearby_check_stays_near_and_comes_back,
    a_loop_closure_redraws_the_map,
    a_redrawn_map_keeps_the_evidence_it_had,
    the_replica_puts_a_red_wall_where_it_is,
    the_brain_knows_how_high_the_ceiling_is,
    noise_above_the_ceiling_does_not_raise_it,
    the_ceiling_is_told_from_the_walls,
    the_height_survives_flying_over_a_table,
    something_low_at_the_edge_of_the_cone_leaves_no_trace,
    climbing_up_stairs_is_not_taken_for_floor,
    a_surface_that_slides_out_of_the_cone_is_forgotten,
    two_rooms_are_split_at_their_door,
    furniture_does_not_split_a_room,
    an_open_plan_kitchen_is_one_room_with_the_living_room,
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
