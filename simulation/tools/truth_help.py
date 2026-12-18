"""The drone's own map, helped by the house's plan where it falls short.

The drone saw 172 m2 of a 388 m2 house in one flight, with holes where it
never looked, phantom blocks where depth guessed wrong, and one 142 m2
room where there are really eight. This takes what it DID see and leans on
the house's own plan for the rest -- the kind of help a floor plan on file
would give a real robot:

    fill    where the drone saw nothing but the plan says floor
    clear   where the drone saw something and the plan says nothing is there
    shape   rooms take their true outlines, names and heights
    size    furniture it looked at gets its true box
    firm    what the drone saw AND the plan agrees with counts as certain

Nothing is invented and nothing is taken on trust alone: a room is kept
only if the drone actually looked into it, a piece of furniture only if it
was looked at. Everything else stays missing, because a map that fills in
rooms nobody visited is a plan, not a map.

The two do not start in the same frame -- the drone's map begins wherever
it was switched on -- so they are first brought into line by turning and
sliding one over the other until they agree.

    python tools/truth_help.py --drone viewer/data/my_apartment_full \\
                               --truth viewer/data/102816036_truth
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import procedural  # noqa: E402

CELL = 0.05               # metres per cell in the helped map
COARSE = 0.10             # metres per cell while searching for the alignment
EDGE = 1.0                # metres of margin around the house

LOOKED_IN = 0.12          # a room is kept if this much of its floor was seen
LOOKED_AT = 0.25          # a thing is kept if this much of its footprint was seen
REACH = 1.2               # metres: help is only given this far from what was seen


def load_drone(where):
    fields = json.loads((where / "map.json").read_text())
    grid = fields["grid"]
    rows, cols = grid["rows"], grid["cols"]
    cell, corner = grid["resolution"], np.array(grid["origin"], float)

    def layer(name):
        return np.frombuffer((where / f"{name}.u8").read_bytes(),
                             np.uint8).reshape(rows, cols)

    def world(mask):
        row, col = np.nonzero(mask)

        return np.stack([corner[0] + (col + 0.5) * cell,
                         corner[1] + (row + 0.5) * cell], axis=1)

    # The drone's own rooms, cell by cell. Its room OUTLINES are not usable
    # for this -- on one house the big room's polygon came out as a 1.1 m
    # sliver while its area said 110 m2 -- but the raster it drew them from
    # is exact, so the raster is what gets asked.
    labels = layer("rooms") if (where / "rooms.u8").exists() else None

    return {
        "fields": fields,
        "mine": ({int(i): world(labels == i) for i in np.unique(labels) if i}
                 if labels is not None else {}),
        "free": world(layer("rolling") == 1),
        "solid": world(layer("solid") == 2),
        "path": np.array(fields["path"], float)[:, :2],
        "points": np.frombuffer((where / "points.f32").read_bytes(),
                                np.float32).reshape(-1, 3).astype(np.float64),
    }


def rasterise(points, low, shape, step):
    """Points to a mask on a fixed grid."""
    mask = np.zeros(shape, np.float32)
    col = ((points[:, 0] - low[0]) / step).astype(np.int64)
    row = ((points[:, 1] - low[1]) / step).astype(np.int64)
    good = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])

    mask[row[good], col[good]] = 1.0

    return mask


def turn(points, angle, about):
    cos, sin = math.cos(angle), math.sin(angle)
    rel = points - about

    return np.stack([cos * rel[:, 0] - sin * rel[:, 1],
                     sin * rel[:, 0] + cos * rel[:, 1]], axis=1)


def align(free, floor_mask, low, step, say, around=None):
    """Turn and slide the drone's free space onto the house's floor.

    The drone's map starts wherever it was switched on, so the two differ
    by a turn and a shift. Every turn is tried; for each, the best shift
    comes straight out of a correlation, which tries every shift at once.
    """
    shape = floor_mask.shape
    target = np.fft.rfft2(floor_mask)
    middle = free.mean(axis=0)
    canvas_low = np.array([-shape[1] * step / 2, -shape[0] * step / 2])

    def score_for(angles):
        best = (-1.0, 0.0, np.zeros(2))

        for angle in angles:
            mask = rasterise(turn(free, angle, middle), canvas_low, shape, step)
            correlation = np.fft.irfft2(target * np.conj(np.fft.rfft2(mask)), shape)
            flat = int(np.argmax(correlation))
            row, col = np.unravel_index(flat, shape)

            if row > shape[0] / 2:
                row -= shape[0]

            if col > shape[1] / 2:
                col -= shape[1]

            fit = float(correlation[np.unravel_index(flat, shape)]) / max(mask.sum(), 1)

            if fit > best[0]:
                best = (fit, angle, np.array([col * step, row * step]))

        return best

    if around:
        # The drone measured which way its walls run, and so does the plan:
        # the turn has to bring one onto the other, give or take a quarter
        # turn. On a long narrow flat the floor overlap is nearly the same
        # over ten degrees either way, so left to itself it can settle
        # several degrees off; the walls cannot.
        fit, angle, slide = score_for(np.radians(np.concatenate(
            [base + np.arange(-1.0, 1.01, 0.25) for base in around])))
    else:
        rough = score_for(np.radians(np.arange(0, 360, 2.0)))
        fine = score_for(np.radians(np.degrees(rough[1]) + np.arange(-2.0, 2.01, 0.25)))
        fit, angle, slide = fine if fine[0] > rough[0] else rough

    # The drone's points were turned about their own middle and drawn on a
    # canvas centred on zero; this puts them back where the house is.
    offset = low + np.array([shape[1] * step / 2, shape[0] * step / 2]) + slide

    say(f"aligned      turned {math.degrees(angle) % 360:.2f} deg, "
        f"{fit * 100:.0f}% of the drone's floor lands on the house's")

    def bring(points):
        flat = turn(points[:, :2], angle, middle) + offset

        if points.shape[1] == 2:
            return flat

        return np.concatenate([flat, points[:, 2:]], axis=1)

    return bring, fit, angle


def turns_from_walls(drone_fields, rooms):
    """The four turns that lay the drone's wall direction onto the plan's,
    or None when either has no walls to say."""
    measured = (drone_fields.get("walls") or {}).get("direction")
    runs = [w for w in procedural.wall_runs(rooms, []) if w["base"] == 0.0]

    if measured is None or not runs:
        return None

    # The plan's main direction: the length-weighted mode of its walls, mod 90.
    angles = np.array([math.degrees(w["angle"]) % 90 for w in runs])
    lengths = np.array([w["size"][0] for w in runs])
    votes, edges = np.histogram(angles, bins=180, range=(0, 90), weights=lengths)
    house = edges[votes.argmax()] + 0.25
    base = (house - float(measured)) % 90

    return [base + k * 90 for k in range(4)]


def align_on_walls(drone_fields, rooms, low, high, say, around):
    """Turn and slide the drone's measured wall lines onto the plan's walls.

    Floor overlap is a blurry thing to line up by: a long, narrow flat
    overlaps itself almost as well a few degrees or half a metre off. Walls
    are thin, so they overlap well only where they really agree. Returns
    (bring, angle), or None when the drone measured no walls to use.
    """
    segments = [(np.array(a, float), np.array(b, float))
                for a, b in (drone_fields.get("walls") or {}).get("segments", [])]
    segments = [(a, b) for a, b in segments if np.linalg.norm(b - a) >= 0.6]

    if not segments or not around:
        return None

    step = CELL
    samples = np.concatenate([a + (b - a) * np.linspace(0, 1, max(int(np.linalg.norm(b - a) / 0.025), 2))[:, None]
                              for a, b in segments])
    shape = (int((high[1] - low[1]) / step), int((high[0] - low[0]) / step))
    target = np.zeros(shape, np.uint8)

    for wall in procedural.wall_runs(rooms, []):
        if wall["base"] == 0.0:
            target |= stamp(procedural.corners_of(wall), low, shape, step).astype(np.uint8)

    # A wall measured a few centimetres to one side still counts.
    target = cv2.dilate(target, np.ones((3, 3), np.uint8)).astype(np.float32)

    def quiet(_line):
        pass

    bring, fit, angle = align(samples, target, low, step, quiet, around)
    say(f"walls        {fit * 100:.0f}% of the drone's measured wall lines land on the "
        f"plan's walls at {math.degrees(angle) % 360:.2f} deg")

    return bring, angle


def stamp(loop, low, shape, step, value=1):
    mask = np.zeros(shape, np.uint8)
    pixels = np.stack([(np.array(loop, float)[:, 0] - low[0]) / step,
                       (np.array(loop, float)[:, 1] - low[1]) / step], axis=1)

    cv2.fillPoly(mask, [pixels.round().astype(np.int32)], int(value))

    return mask.astype(bool)


def main(args):
    started = time.monotonic()

    def say(line):
        print(f"  {line}   [{time.monotonic() - started:.0f}s]", flush=True)

    drone = load_drone(Path(args.drone))
    house = json.loads((Path(args.truth) / "map.json").read_text())
    rooms = [r for r in house["rooms"] if not r.get("outdoors")]

    corners = np.array([p for room in rooms for p in room["polygons"][0]], float)
    low, high = corners.min(axis=0) - EDGE, corners.max(axis=0) + EDGE
    shape = (int((high[1] - low[1]) / CELL), int((high[0] - low[0]) / CELL))
    rough_shape = (int((high[1] - low[1]) / COARSE), int((high[0] - low[0]) / COARSE))

    print(f"{drone['fields']['name']} helped by {house['name']}")
    say(f"drone        {len(drone['free']):,} free cells, {len(drone['solid']):,} solid")

    floor = np.zeros(shape, bool)

    for room in rooms:
        floor |= stamp(room["polygons"][0], low, shape, CELL)

    rough_floor = np.zeros(rough_shape, np.float32)

    for room in rooms:
        rough_floor[stamp(room["polygons"][0], low, rough_shape, COARSE)] = 1.0

    around = turns_from_walls(drone["fields"], rooms)
    bring, fit, angle = align(drone["free"], rough_floor, low, COARSE, say, around=around)
    walled = align_on_walls(drone["fields"], rooms, low, high, say, around)

    if walled is not None:
        bring, angle = walled
        landed = rasterise(bring(drone["free"]), low, rough_shape, COARSE) > 0
        fit = float((landed & (rough_floor > 0)).sum()) / max(landed.sum(), 1)
        say(f"aligned      {fit * 100:.0f}% of the drone's floor lands on the house's")

    if fit < 0.35:
        raise SystemExit("The two maps do not agree well enough to help.")

    free = rasterise(bring(drone["free"]), low, shape, CELL) > 0
    solid = rasterise(bring(drone["solid"]), low, shape, CELL) > 0
    seen = cv2.dilate((free | solid).astype(np.uint8),
                      np.ones((3, 3), np.uint8)).astype(bool)

    # Where the help is allowed to reach: near what the drone actually saw.
    near = cv2.dilate(seen.astype(np.uint8),
                      np.ones((int(REACH / CELL) * 2 + 1,) * 2, np.uint8)).astype(bool)

    walls = np.zeros(shape, bool)

    for wall in procedural.wall_runs(rooms, []):
        if wall["base"] == 0.0:
            walls |= stamp(procedural.corners_of(wall), low, shape, CELL)

    things = np.zeros(shape, bool)
    kept_things = []

    for thing in house.get("objects", []):
        if min(thing["size"][0], thing["size"][1]) < 0.05 or thing["size"][2] < 0.03:
            continue

        footprint = stamp(procedural.footprint_of(thing), low, shape, CELL)

        if footprint.sum() and (seen & footprint).sum() / footprint.sum() >= LOOKED_AT:
            things |= footprint
            kept_things.append(thing)

    # 1. fill: floor the plan knows about, near where the drone has been
    filled = floor & ~free & near & ~walls & ~things
    # 2. clear: the drone saw something where there is nothing
    phantom = solid & floor & ~walls & ~things
    # 3. firm: seen AND agreed with
    firm = (free & floor) | (solid & (walls | things))

    kept_rooms = []

    for room in rooms:
        inside = stamp(room["polygons"][0], low, shape, CELL)
        looked = (seen & inside).sum() / max(inside.sum(), 1)

        if looked >= LOOKED_IN:
            room = dict(room, seen=round(float(looked), 3), named_by="truth")
            kept_rooms.append(room)

    # Whose rooms are these? The shapes are the house's, because a drone
    # that saw three walls of a room still only saw three walls. The NAMES
    # can be the drone's own, and when they are, the map stops borrowing a
    # conclusion it never reached: if the drone ran two rooms together,
    # both halves say so by carrying the same name.
    names = {r["name"] for r in kept_rooms}
    kept_things = [t for t in kept_things if not t.get("room") or t["room"] in names]

    if args.own_names:
        called = {r.get("id", n + 1): r.get("name") or f"Room {n + 1}"
                  for n, r in enumerate(drone["fields"].get("rooms", []))}
        mine = [(called.get(i, f"Room {i}"),
                 rasterise(bring(spots), low, shape, CELL) > 0)
                for i, spots in drone["mine"].items()]

        taken, instead = set(), {}

        for room in kept_rooms:
            inside = stamp(room["polygons"][0], low, shape, CELL)
            best, share = None, 0.0

            for name, patch in mine:
                overlap = float((patch & inside).sum()) / max(int(inside.sum()), 1)

                if overlap > share:
                    best, share = name, overlap

            # Any overlap at all is enough to take the name. A drone that
            # ran eight rooms together into one has one name covering all
            # eight, and saying so in eight matching patches of colour is
            # the whole point; demanding a good overlap first would have
            # thrown that away and left the map reading "unnamed".
            if best is None or share < 0.02:
                best = "unnamed"
            else:
                taken.add(best)

            instead[room["name"]] = best
            room["named_by"] = "drone"
            room["label"] = None          # it never worked out what kind it is

        for room in kept_rooms:
            room["name"] = instead[room["name"]]

        for thing in kept_things:
            if thing.get("room") in instead:
                thing["room"] = instead[thing["room"]]

        say(f"naming       the drone's own {len(taken)} names over "
            f"{len(kept_rooms)} rooms it looked into")

    doors = [d for d in house.get("doors", [])
             if stamp([[d["xy"][0] - 0.3, d["xy"][1] - 0.3],
                       [d["xy"][0] + 0.3, d["xy"][1] - 0.3],
                       [d["xy"][0] + 0.3, d["xy"][1] + 0.3],
                       [d["xy"][0] - 0.3, d["xy"][1] + 0.3]], low, shape, CELL)[near].any()]

    say(f"filled       {filled.sum() * CELL * CELL:.0f} m2 of floor the drone never saw")
    say(f"cleared      {phantom.sum() * CELL * CELL:.1f} m2 of phantom blocks")
    say(f"firm         {firm.sum() * CELL * CELL:.0f} m2 agreed by both")
    say(f"rooms        {len(kept_rooms)} of {len(rooms)} looked into")
    say(f"furniture    {len(kept_things)} "
        f"of {len(house.get('objects', []))} looked at")
    say(f"doorways     {len(doors)} of {len(house.get('doors', []))}")

    out = Path(args.out) if args.out else PROJECT_ROOT / "viewer" / "data" / "my_apartment_helped"
    out.mkdir(parents=True, exist_ok=True)

    helped = {
        "name": f"{drone['fields']['name']} (helped)",
        "scene": drone["fields"].get("scene"),
        "helped": True,
        "grid": {
            "rows": shape[0], "cols": shape[1], "resolution": CELL,
            "origin": [round(float(low[0]), 3), round(float(low[1]), 3)],
            "codes": {"unknown": 0, "free": 1, "solid": 2},
        },
        "walls": {"outlines": [], "segments": [], "metres": 0.0},
        "rooms": kept_rooms,
        "objects": kept_things,
        "doors": doors,
        "path": [[round(float(x), 3), round(float(y), 3)]
                 for x, y in bring(drone["path"])],
        "points": {"count": len(drone["points"])},
        "ceiling_height": house.get("ceiling_height"),
        "help": {
            "turned_degrees": round(math.degrees(angle) % 360, 2),
            "fit": round(float(fit), 3),
            "seen_m2": round(float(seen.sum() * CELL * CELL), 1),
            "filled_m2": round(float(filled.sum() * CELL * CELL), 1),
            "cleared_m2": round(float(phantom.sum() * CELL * CELL), 2),
            "firm_m2": round(float(firm.sum() * CELL * CELL), 1),
            "rooms_kept": [len(kept_rooms), len(rooms)],
            "things_kept": [len(kept_things), len(house.get("objects", []))],
        },
        "stats": {
            "rooms": len(kept_rooms),
            "objects": len(kept_things),
            "floor_m2": round(sum(r["area"] for r in kept_rooms), 1),
        },
        "missing": [],
    }

    (out / "map.json").write_text(json.dumps(helped, indent=1))

    # The layers, in the same shape as every other export.
    state = np.zeros(shape, np.uint8)
    state[free | filled] = 1
    state[(solid & ~phantom) | (walls & near) | (things & near)] = 2

    (out / "rolling.u8").write_bytes(state.tobytes())
    (out / "solid.u8").write_bytes(np.where(state == 2, 2, 0).astype(np.uint8).tobytes())
    (out / "walls.u8").write_bytes(walls.astype(np.uint8).tobytes())

    # Where each cell's answer came from: 1 the drone, 2 the plan.
    source = np.zeros(shape, np.uint8)
    source[seen] = 1
    source[filled] = 2
    (out / "source.u8").write_bytes(source.tobytes())

    moved = bring(drone["points"])
    (out / "points.f32").write_bytes(moved.astype(np.float32).tobytes())

    for name in ("colours.u8", "flags.u8"):
        if (Path(args.drone) / name).exists():
            (out / name).write_bytes((Path(args.drone) / name).read_bytes())

    say(f"written      {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone", required=True, help="the drone's export")
    parser.add_argument("--truth", required=True, help="the house's own plan")
    parser.add_argument("--out", help="where to write the helped map")
    parser.add_argument("--own-names", action="store_true",
                        help="keep the drone's own room names, not the house's")

    main(parser.parse_args())
