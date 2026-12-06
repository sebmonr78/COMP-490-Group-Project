"""How close a drone map is to the house -- the examiner's view.

Nothing here goes back into the map: the map is built first (drone_layout.py),
then this compares it with the house's own plan and says, part by part,
what it got right and where it falls short -- so the next fix is aimed at
the right part, and a fix that only looks better can be caught.

    floor      share of the real floor the map's rooms cover, and share of
               the map's rooms that is real floor
    walls      metres of real wall drawn (within NEAR of a drawn wall), and
               metres of drawn wall that stand on a real wall
    rooms      real rooms found (half of each covered), and whether each is
               its own room or merged with others
    furniture  real pieces found (overlap IoU >= 0.3), and drawn pieces
               that stand on real furniture
    doors      real doorways drawn, and drawn doors that are real
    path       if the flight's true path is given: how far the map's path
               lies from it (shows whether the map is in the right place)

    python tools/map_checks.py --map viewer/data/lc4_own \\
        --truth viewer/data/102816036_truth \\
        --record ~/delta-speedtest/lc4-old_route/record

Writes checks.json into the map folder.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import procedural  # noqa: E402
import truth_help  # noqa: E402

CELL = truth_help.CELL
NEAR = 0.15                    # m: a wall drawn this close to a real one counts
FOUND_IOU = 0.3                # a drawn piece overlapping a real one this much found it
DOOR_NEAR = 0.4                # m
SMALL_ROOM = 1.5               # m2: real rooms smaller than this are not counted
NOT_FURNITURE = {"carpet", "rug", "skirting boards & trims", "curtain", "door", "window"}


def main(args):
    where = Path(args.map)
    drawn = json.loads((where / "map.json").read_text())
    house = json.loads((Path(args.truth) / "map.json").read_text())

    real_rooms = [r for r in house["rooms"] if not r.get("outdoors")]
    corners = np.array([p for r in real_rooms for p in r["polygons"][0]], float)
    low = corners.min(axis=0) - 1.0
    high = corners.max(axis=0) + 1.0
    shape = (int((high[1] - low[1]) / CELL) + 1, int((high[0] - low[0]) / CELL) + 1)

    def poly(loop):
        return truth_help.stamp(loop, low, shape, CELL).astype(bool)

    def boxes(items):
        mask = np.zeros(shape, bool)

        for item in items:
            mask |= poly(procedural.corners_of(item))

        return mask

    def metres_to(mask):
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * CELL

    def at(field, pts):
        c = np.clip(((pts[:, 0] - low[0]) / CELL).astype(int), 0, shape[1] - 1)
        r = np.clip(((pts[:, 1] - low[1]) / CELL).astype(int), 0, shape[0] - 1)
        return field[r, c]

    def centre_line(wall):
        a = wall["angle"]
        way = np.array([np.cos(a), np.sin(a)])
        half = wall["size"][0] / 2
        n = max(2, int(wall["size"][0] / CELL) + 1)
        return np.array(wall["centre"]) + np.outer(np.linspace(-half, half, n), way), wall["size"][0]

    checks = {"map": drawn.get("name")}

    # Floor
    real_floor = np.zeros(shape, bool)
    real_masks = []

    for r in real_rooms:
        m = poly(r["polygons"][0])
        real_masks.append((r, m))
        real_floor |= m

    my_masks = [(r, poly(r["polygons"][0])) for r in drawn["rooms"]]
    my_floor = np.zeros(shape, bool)

    for _, m in my_masks:
        my_floor |= m

    my_masks = [(r, m) for r, m in my_masks if r.get("is_room") is not False]

    a = CELL * CELL
    checks["floor"] = {
        "real_m2": round(real_floor.sum() * a, 1), "drawn_m2": round(my_floor.sum() * a, 1),
        "real_covered": round((real_floor & my_floor).sum() / max(real_floor.sum(), 1), 3),
        "drawn_on_real": round((real_floor & my_floor).sum() / max(my_floor.sum(), 1), 3)}

    # Walls
    real_openings = [(d["xy"], max(d.get("width", 0.9), 0.8)) for d in house.get("doors", [])]
    real_walls = [w for w in procedural.wall_runs(real_rooms, real_openings) if w["base"] == 0.0]
    my_walls = drawn.get("wall_boxes") or procedural.wall_runs(
        drawn["rooms"], [(d["xy"], d.get("width", 0.9)) for d in drawn.get("doors", [])])
    to_mine, to_real = metres_to(boxes(my_walls)), metres_to(boxes(real_walls))
    real_m = got_m = 0.0

    for w in real_walls:
        line, length = centre_line(w)
        real_m += length
        got_m += length * (at(to_mine, line) <= NEAR).mean()

    my_m = good_m = 0.0

    for w in my_walls:
        line, length = centre_line(w)
        my_m += length
        good_m += length * (at(to_real, line) <= NEAR + w["size"][1] / 2).mean()

    checks["walls"] = {"real_m": round(real_m, 1), "real_drawn_m": round(got_m, 1),
                       "real_drawn": round(got_m / max(real_m, 1e-6), 3),
                       "drawn_m": round(my_m, 1), "drawn_on_real_m": round(good_m, 1),
                       "drawn_on_real": round(good_m / max(my_m, 1e-6), 3)}

    # Rooms
    counted = [(r, m) for r, m in real_masks if m.sum() * a >= SMALL_ROOM]
    found, best_of = [], {}

    for r, m in counted:
        shares = [((m & mm).sum() / m.sum(), i) for i, (_, mm) in enumerate(my_masks)]
        share, i = max(shares, default=(0.0, None))

        if (m & my_floor).sum() >= 0.5 * m.sum():
            found.append(r["name"])
            best_of[r["name"]] = i

    holders = {}

    for name, i in best_of.items():
        holders.setdefault(i, []).append(name)

    alone = sum(1 for names in holders.values() if len(names) == 1)
    merged = sorted((names for names in holders.values() if len(names) > 1), key=len, reverse=True)
    checks["rooms"] = {"real": len(counted), "found": len(found), "drawn": len(my_masks),
                       "found_as_own_room": alone,
                       "merged_groups": [len(g) for g in merged],
                       "biggest_merge": merged[0] if merged else []}

    # Furniture
    real_things = [t for t in house.get("objects", [])
                   if t["category"] not in NOT_FURNITURE and t.get("base", 0.0) <= 0.3]
    real_feet = [(t, poly(procedural.footprint_of(t))) for t in real_things]
    real_feet = [(t, f) for t, f in real_feet if f.sum() * a >= 0.05]
    my_feet = [(t, poly(procedural.footprint_of(t))) for t in drawn.get("objects", [])]
    any_real = np.zeros(shape, bool)

    for _, f in real_feet:
        any_real |= f

    hit = 0

    for t, f in real_feet:
        if any((f & g).sum() / max((f | g).sum(), 1) >= FOUND_IOU for _, g in my_feet):
            hit += 1

    on_real = sum(1 for _, g in my_feet if g.sum() and (g & any_real).sum() >= 0.5 * g.sum())
    squared = sum(1 for t, _ in my_feet if t.get("squared_by_plan"))
    checks["furniture"] = {"real": len(real_feet), "found": hit,
                           "found_share": round(hit / max(len(real_feet), 1), 3),
                           "drawn": len(my_feet), "drawn_on_real": on_real,
                           "drawn_on_real_share": round(on_real / max(len(my_feet), 1), 3),
                           "squared_by_plan": squared}

    # Doors
    real_doors = house.get("doors", [])
    my_doors = drawn.get("doors", [])
    near = lambda d, others: any(np.hypot(d["xy"][0] - o["xy"][0], d["xy"][1] - o["xy"][1])
                                 <= DOOR_NEAR for o in others)
    checks["doors"] = {"real": len(real_doors), "found": sum(near(d, my_doors) for d in real_doors),
                       "drawn": len(my_doors), "drawn_real": sum(near(d, real_doors) for d in my_doors)}

    # Path
    if args.record:
        from scipy.spatial import cKDTree

        lens = np.array([json.loads(l)["lens"] for l in open(Path(args.record).expanduser() / "truth.jsonl")])
        true = np.c_[lens[:, 0], -lens[:, 2]]
        mine = np.array(drawn["path"], float)[:, :2]
        d, _ = cKDTree(true).query(mine)
        checks["path"] = {"median_m": round(float(np.median(d)), 3),
                          "p90_m": round(float(np.percentile(d, 90)), 3)}

    (where / "checks.json").write_text(json.dumps(checks, indent=1))
    show(checks)


def show(c):
    f, w, r, t, d = c["floor"], c["walls"], c["rooms"], c["furniture"], c["doors"]
    print(f"checks for {c['map']}")
    if "path" in c:
        print(f"  place      its path lies {c['path']['median_m'] * 100:.0f} cm from the true path "
              f"(90%: {c['path']['p90_m'] * 100:.0f} cm)")
    print(f"  floor      covers {f['real_covered']:.0%} of the real floor; "
          f"{f['drawn_on_real']:.0%} of what it drew is real floor")
    print(f"  walls      {w['real_drawn_m']:.0f} of {w['real_m']:.0f} m of real wall drawn "
          f"({w['real_drawn']:.0%}); {w['drawn_on_real']:.0%} of its {w['drawn_m']:.0f} m stands on a real wall")
    print(f"  rooms      {r['found']} of {r['real']} real rooms found, {r['found_as_own_room']} "
          f"as a room of their own; {r['drawn']} drawn; merges {r['merged_groups']}")
    print(f"  furniture  {t['found']} of {t['real']} real pieces found ({t['found_share']:.0%}); "
          f"{t['drawn_on_real_share']:.0%} of its {t['drawn']} stand on real furniture")
    print(f"  doors      {d['found']} of {d['real']} real doorways drawn; "
          f"{d['drawn_real']} of its {d['drawn']} doors are real")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--record", help="the flight's record folder, with truth.jsonl")
    main(parser.parse_args())
