"""Draw the drone's maps on the whole house, not on the part it reached.

Side by side, two maps drawn on two different sheets of paper cannot be
compared: the drone's half-mapped house fills its page just as the plan
fills its own, and the eye reads them as the same size. Given the house's
own frame, the drone's maps show the rooms it never entered as the empty
space they are.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------- forms ----
p = ROOT / "tools" / "map_forms.py"
t = p.read_text()

old = """    low, high = bounds(rooms)"""
new = """    low, high = bounds(rooms)

    if args.frame:
        # Someone else's paper: the whole house, so what is missing shows.
        other = json.loads((Path(args.frame) / "map.json").read_text())
        low, high = bounds([r for r in other["rooms"] if not r.get("outdoors")])"""
assert old in t
t = t.replace(old, new, 1)

old = """    parser.add_argument("--yaw", type=float, default=0.6)"""
new = """    parser.add_argument("--frame", default=None,
                        help="draw on this map's paper instead of its own")
    parser.add_argument("--yaw", type=float, default=0.6)"""
assert old in t
p.write_text(t.replace(old, new, 1))
print("map_forms: --frame")

# -------------------------------------------------------------- export ----
p = ROOT / "tools" / "web_export.py"
t = p.read_text()

old = """    corners = np.array([p for room in rooms for p in room["polygons"][0]], float)
    low, high = corners.min(axis=0), corners.max(axis=0)"""
new = """    framing = rooms

    if args.frame:
        other = json.loads((Path(args.frame).expanduser() / "map.json").read_text())
        framing = [r for r in other["rooms"] if not r.get("outdoors")]

    corners = np.array([p for room in framing for p in room["polygons"][0]], float)
    low, high = corners.min(axis=0), corners.max(axis=0)"""
assert old in t
t = t.replace(old, new, 1)

old = """    parser.add_argument("--name","""
new = """    parser.add_argument("--frame", default=None,
                        help="show the extent of this map instead of its own")
    parser.add_argument("--name","""
assert old in t
p.write_text(t.replace(old, new, 1))
print("web_export: --frame")
