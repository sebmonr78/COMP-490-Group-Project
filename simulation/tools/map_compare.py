"""What changed between two maps of one house -- both the drone's own.

Two maps of one house start at the same dock and are turned by the same
walls (scan_flat.own_spot), so they already lie nearly on top of each
other. What is left (a few cm, a fraction of a degree, from the drone's own
drift) is taken out by sliding the BEFORE map's walls over the AFTER map's
until they sit closest (a small search, walls only: furniture is what may
have changed). Then, cell by cell, only where BOTH maps saw:

    appeared   something stands now where the floor was clear before
    gone       the floor is clear now where something stood before
    changed    something stood in both, but its height moved by > RAISED

with a cell of slack each way (the scans are soft), and patches smaller
than SMALLEST left out as noise. And the things YOLOE found: the same kind
within SAME of where it was is the same thing; else, the same kind within
MOVED is that thing moved; what is left was added or removed.

Everything is given in the AFTER map's own metres, so the viewer can draw
it over that map.

    python tools/map_compare.py web/data/drone3 web/data/maps/h3/2026-12-06_1000 OUT_DIR
writes OUT_DIR/compare.json and OUT_DIR/changes.png (the AFTER floor plan with the changes on it)
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

SLACK = 2            # cells (10 cm): a standing cell this near one in the other map is the same
SMALLEST = 0.08      # m2: a change smaller than this is the scans' noise
RAISED = 0.3         # m: a standing cell whose height moved this much changed
SEARCH = 8           # cells (40 cm) each way, for lining the maps up
TURNS = np.radians(np.arange(-2.0, 2.01, 0.25))
SAME = 0.5           # m: one kind this near where it was: the same thing
MOVED = 4.0          # m: ... this near: that thing, moved
PIXEL = 0.0125       # m: the flat pictures' pixel (scan_flat.PIXEL)
GREEN, RED, AMBER = (46, 170, 90), (220, 60, 60), (235, 160, 30)


def load(folder):
    folder = Path(folder)
    cells = np.load(folder / "cells.npz")
    names = [str(n) for n in cells["names"]]
    kinds = cells["kinds"]
    things = json.loads((folder / "things.json").read_text())["things"] if (folder / "things.json").exists() else []

    return {
        "folder": folder,
        "low": cells["low"].astype(float),
        "cell": float(cells["cell"]),
        "top": cells["top"].astype(np.float32),
        "seen": kinds != names.index("unseen"),
        "standing": np.isin(kinds, [names.index(k) for k in ("object", "tall thing", "wall")]),
        "floor": np.isin(kinds, [names.index(k) for k in ("floor", "doorway")]),
        "walls": np.isin(kinds, [names.index(k) for k in ("wall", "tall thing")]),
        "things": things,
        "map": json.loads((folder / "map.json").read_text()),
    }


def warp(raster, matrix, shape, nearest=True):
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(raster, matrix, (shape[1], shape[0]), flags=flag, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def line_up(before, after):
    """The move (in AFTER's cells) that lays BEFORE's walls best over AFTER's.
    Returns a 2x3 matrix: BEFORE's cell (col, row) -> AFTER's."""
    cell = after["cell"]
    base = (before["low"] - after["low"]) / cell            # where BEFORE's cells start, in AFTER's
    far = cv2.distanceTransform((~after["walls"]).astype(np.uint8), cv2.DIST_L2, 3)
    far = np.minimum(far, 10)
    rows, cols = np.nonzero(before["walls"])
    points = np.c_[cols, rows].astype(float) + base
    middle = points.mean(axis=0)
    best = (np.inf, 0.0, 0.0, 0.0)

    for turn in TURNS:
        c, s = math.cos(turn), math.sin(turn)
        spun = (points - middle) @ np.array([[c, s], [-s, c]]) + middle

        for dx in range(-SEARCH, SEARCH + 1):
            for dy in range(-SEARCH, SEARCH + 1):
                col = np.round(spun[:, 0] + dx).astype(int)
                row = np.round(spun[:, 1] + dy).astype(int)
                inside = (col >= 0) & (col < far.shape[1]) & (row >= 0) & (row < far.shape[0])
                score = far[row[inside], col[inside]].mean() if inside.mean() > 0.5 else np.inf

                if score < best[0]:
                    best = (score, turn, dx, dy)

    score, turn, dx, dy = best
    c, s = math.cos(turn), math.sin(turn)
    spin = np.array([[c, -s], [s, c]])
    shift = spin @ base - spin @ middle + middle + [dx, dy]

    return np.c_[spin, shift], {"cm": [round(dx * cell * 100), round(dy * cell * 100)],
                                "degrees": round(math.degrees(turn), 2),
                                "wall_gap_cm": round(float(score) * cell * 100, 1)}


def patches(mask, top, after, change, body=None):
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    cell = after["cell"]

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA] * cell * cell

        if area < SMALLEST:
            labels[labels == i] = 0
            continue

        piece = labels == i
        # For drawing, like a highlighter stroke: the piece with its notches
        # filled (a strip left by a stool that stayed), as one smooth patch.
        # The areas above stay the piece's own.
        # `body`: what stood in one map and not the other -- the whole thing
        # this piece is part of (the island where it was, stools left out).
        if body is not None:
            parts, owner = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
            ids = np.unique(owner[piece & body])
            piece_body = np.isin(owner, ids[ids > 0]) | piece
        else:
            piece_body = piece
        shown = cv2.morphologyEx(piece_body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        shown = (shown > 0) | piece_body
        edges, _ = cv2.findContours(shown.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(edges, key=cv2.contourArea))
        if body is None and shown.sum() > 0.6 * cv2.contourArea(hull):   # an island with bites: the hull
            sheet = np.zeros(shown.shape, np.uint8)
            cv2.fillPoly(sheet, [hull], 1)
            shown = (sheet > 0) | shown
            edges, _ = cv2.findContours(shown.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge = cv2.approxPolyDP(max(edges, key=cv2.contourArea), 1.5, True)[:, 0, :].astype(float)
        runs = []                       # its cells, row by row: [x0, x1, y0, y1] metres, to fill it
        for row in np.nonzero(shown.any(axis=1))[0]:
            line = np.r_[0, shown[row].astype(np.int8), 0]
            starts, ends = np.nonzero(np.diff(line) == 1)[0], np.nonzero(np.diff(line) == -1)[0]
            for a, b in zip(starts, ends):
                runs.append([round(float(after["low"][0] + a * cell), 3), round(float(after["low"][0] + b * cell), 3),
                             round(float(after["low"][1] + row * cell), 3),
                             round(float(after["low"][1] + (row + 1) * cell), 3)])
        out.append({"change": change, "area": round(float(area), 2),
                    "outline": np.round(after["low"] + (edge + 0.5) * cell, 3).tolist(), "runs": runs,
                    "xy": np.round(after["low"] + (centres[i] + 0.5) * cell, 2).tolist(),
                    "height": round(float(np.percentile(top[piece], 90)), 2),
                    "size": [round(float(stats[i, cv2.CC_STAT_WIDTH] * cell), 2),
                             round(float(stats[i, cv2.CC_STAT_HEIGHT] * cell), 2)]})

    return labels > 0, out


def match_things(before, after, matrix):
    """The things: the same, moved, added, removed."""
    cell, low_a = after["cell"], after["low"]
    spin, shift = matrix[:, :2], matrix[:, 2]

    def placed(thing):  # BEFORE's metres -> AFTER's metres
        at = (np.array(thing["xy"]) - before["low"]) / cell - 0.5
        return low_a + (spin @ at + shift + 0.5) * cell

    old = [dict(t, at=placed(t)) for t in before["things"]]
    new = [dict(t, at=np.array(t["xy"])) for t in after["things"]]
    same, moved = [], []

    for reach, into in ((SAME, same), (MOVED, moved)):
        pairs = sorted(((np.linalg.norm(o["at"] - n["at"]), i, j) for i, o in enumerate(old)
                        for j, n in enumerate(new) if o["kind"] == n["kind"] and not o.get("taken")
                        and not n.get("taken")), key=lambda p: p[0])

        for gap, i, j in pairs:
            if gap > reach or old[i].get("taken") or new[j].get("taken"):
                continue
            old[i]["taken"] = new[j]["taken"] = True
            into.append({"kind": new[j]["kind"], "from": np.round(old[i]["at"], 2).tolist(),
                         "to": new[j]["xy"], "metres": round(float(gap), 2), "size": new[j]["size"]})

    def short(t):
        return {"kind": t["kind"], "xy": np.round(t["at"], 2).tolist(), "size": t["size"], "height": t["height"]}

    return {"same": len(same), "moved": moved, "added": [short(t) for t in new if not t.get("taken")],
            "removed": [short(t) for t in old if not t.get("taken")]}


def picture(after, marks, out):
    plan = cv2.imread(str(after["folder"] / "5_floor_plan.png"))
    tall = plan.shape[0]
    scale = int(round(after["cell"] / PIXEL))
    rows, cols = after["seen"].shape
    paint = np.zeros((rows, cols, 3), np.uint8)
    used = np.zeros((rows, cols), bool)

    for mask, colour in marks:
        paint[mask] = colour[::-1]
        used |= mask

    paint = np.repeat(np.repeat(paint[::-1], scale, 0), scale, 1)
    used = np.repeat(np.repeat(used[::-1], scale, 0), scale, 1)
    faded = (plan * 0.55 + 255 * 0.45).astype(np.uint8)
    top = tall - used.shape[0]
    region = faded[top:top + used.shape[0], :used.shape[1]]
    region[used] = paint[used]
    cv2.imwrite(str(out), faded)


def marks(after, layers, out):
    """The changes alone, see-through elsewhere, the size of the AFTER map's
    flat pictures: the lab lays it over the scan's photo from above (or its
    floor plan). Each change filled lightly and edged strongly."""
    tall, wide = cv2.imread(str(after["folder"] / "4_topdown_photo.png")).shape[:2]
    scale = int(round(after["cell"] / PIXEL))
    sheet = np.zeros((tall, wide, 4), np.uint8)

    for mask, colour in layers:
        big = np.repeat(np.repeat(mask[::-1].astype(np.uint8), scale, 0), scale, 1)
        part = np.zeros((tall, wide), np.uint8)
        top = tall - big.shape[0]
        part[top:top + big.shape[0], :min(wide, big.shape[1])] = big[:, :wide]
        bgr = colour[::-1]
        sheet[part > 0] = (*bgr, 120)
        edges, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(sheet, edges, -1, (*bgr, 255), 4)

    cv2.imwrite(str(out), sheet)


def tolerances(least, cell):
    """One setting for the person comparing: differences under `least`
    metres are the scans' own noise (a wall drawn 3 cm over, a chair seen a
    hand's width from where it was), and are not shown."""
    global SLACK, SMALLEST, RAISED, SAME

    SLACK = max(2, int(math.ceil(least / cell)))       # standing this near in the other map: the same
    SMALLEST = max(0.08, least * least)                # a patch smaller than least x least: noise
    RAISED = max(0.3, least)                           # height moved less than this: the same
    SAME = max(0.5, least)                             # a thing found this near where it was: not moved


def main(args):
    before, after = load(args.before), load(args.after)
    tolerances(args.least, after["cell"])
    matrix, fit = line_up(before, after)
    shape = after["seen"].shape
    moved = {k: warp(before[k].astype(np.uint8), matrix, shape).astype(bool) for k in ("seen", "standing", "floor")}
    moved_top = warp(before["top"], matrix, shape)
    both = moved["seen"] & after["seen"]
    near = np.ones((2 * SLACK + 1, 2 * SLACK + 1), np.uint8)
    grown_before = cv2.dilate(moved["standing"].astype(np.uint8), near).astype(bool)
    grown_after = cv2.dilate(after["standing"].astype(np.uint8), near).astype(bool)
    tidy = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

    # The setting decides WHICH changes are real; each real one is then drawn
    # whole, as the scans give it with only the least slack (2 cells): else
    # a big slack also eats the edges of a real change next to things that
    # stayed (an island's old spot beside its stools).
    least = np.ones((5, 5), np.uint8)
    close_before = cv2.dilate(moved["standing"].astype(np.uint8), least).astype(bool)
    close_after = cv2.dilate(after["standing"].astype(np.uint8), least).astype(bool)

    def whole(kept, raw):
        count, labels = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
        ids = np.unique(labels[kept & raw])
        return kept | np.isin(labels, ids[ids > 0])

    appeared, _ = patches(tidy(both & after["standing"] & ~grown_before & moved["floor"]), after["top"], after, "")
    gone, _ = patches(tidy(both & moved["standing"] & ~grown_after & after["floor"]), moved_top, after, "")
    raised = tidy(both & after["standing"] & moved["standing"] & (np.abs(after["top"] - moved_top) > RAISED))
    appeared, new_parts = patches(whole(appeared, tidy(both & after["standing"] & ~close_before & moved["floor"])),
                                  after["top"], after, "appeared", after["standing"] & ~moved["standing"])
    gone, old_parts = patches(whole(gone, tidy(both & moved["standing"] & ~close_after & after["floor"])),
                              moved_top, after, "gone", moved["standing"] & ~after["standing"])
    raised, height_parts = patches(raised, after["top"], after, "changed height")
    things = match_things(before, after, matrix)

    # AFTER's metres -> BEFORE's (line_up undone), as x' = A x + t, so the
    # viewer can draw the changes over the base map too.
    cell = after["cell"]
    back = np.linalg.inv(matrix[:, :2])

    def to_before(m):
        at = back @ ((np.asarray(m, float) - after["low"]) / cell - 0.5 - matrix[:, 2])
        return before["low"] + (at + 0.5) * cell

    origin = to_before([0.0, 0.0])
    to_base = np.c_[to_before([1.0, 0.0]) - origin, to_before([0.0, 1.0]) - origin, origin]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    picture(after, [(gone, RED), (appeared, GREEN), (raised, AMBER)], out / "changes.png")
    marks(after, [(raised, AMBER), (gone, RED), (appeared, GREEN)], out / "marks.png")
    cell2 = after["cell"] ** 2
    result = {
        "before": str(args.before), "after": str(args.after),
        "lined_up": fit,
        "to_base": np.round(to_base, 6).tolist(),
        "ignored_under_m": args.least,
        "tolerances": {"slack_m": round(SLACK * after["cell"], 2), "smallest_patch_m2": round(SMALLEST, 3),
                       "height_m": RAISED, "thing_same_m": SAME},
        "seen_by_both_m2": round(float(both.sum() * cell2), 1),
        "totals_m2": {"appeared": round(float(appeared.sum() * cell2), 2), "gone": round(float(gone.sum() * cell2), 2),
                      "changed height": round(float(raised.sum() * cell2), 2)},
        "changes": sorted(new_parts + old_parts + height_parts, key=lambda c: -c["area"]),
        "things": things,
        "picture": "changes.png",
        "marks": "marks.png",
        "after_folder": str(Path(args.after).resolve().relative_to(Path(__file__).resolve().parents[1] / "web" / "data")),
        "pixel": PIXEL, "bounds": after["map"]["bounds"],
    }
    (out / "compare.json").write_text(json.dumps(result, indent=1))
    t = things
    print(f"lined up: {fit}; seen by both {result['seen_by_both_m2']} m2")
    print(f"cells: {result['totals_m2']}; {len(result['changes'])} patches")
    print(f"things: {t['same']} the same, {len(t['moved'])} moved, {len(t['added'])} added, {len(t['removed'])} removed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("out")
    parser.add_argument("--least", type=float, default=0.3,
                        help="m: differences under this are scan noise and not shown (default 0.3)")
    main(parser.parse_args())
