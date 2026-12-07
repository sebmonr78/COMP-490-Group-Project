"""The House lab's jobs: remap a house or one room, compare two maps, save a
version of a house. Run by web/serve.py, one job at a time (one simulator,
one GPU); each job writes its state to web/data/jobs/JOB.json as it goes.

    remap --house h4 --version V --scope house                whole house, ~40 min
    remap --house h4 --version V --scope room --base MAP --room NAME
                                                              one room, ~15-20 min
    remap --house h4 --version V --scope area --base MAP --area ASK.json
                                                              rooms, a drawn region, the space
                                                              round an object, an earlier area
    newenv --house h5 --scene SCENE --name N [--about A]      a new environment, flown whole
    (remap / newenv --looking sofa,television: what the person asked the drone to look for)
    compare --house h4 --a MAP --b MAP [--least 0.3]          seconds (differences under --least m not shown)
    area --house h3 --a MAP                                   a room map registered before maps kept their area
    save --house h4 --edit EDIT.json                          a new version, seconds
    rename --house h3 --a MAP --name "After the move"         the name the user gave a scan

A room remap: the drone flies from its dock to the room the user clicked --
its outline is the drone's OWN map's (the base map's) -- scans it as it
scans a house, and flies home. That room's scan is laid into the base map:
the base's blobs over the room's floor go, the new flight's blobs over it
come in; walls and every other room stay the base's. The same with the
things' sightings. Then every map is made again from the spliced scan.

The one examiner step: turning the clicked room's outline into Habitat's
metres, so the scripted "pilot" knows where to fly. That uses where the
dock really stands and which way it faces (a run's truth.jsonl, first
line) -- the drone itself is told nothing; the brain flies as always.
"""

import argparse
import datetime
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
WEB = SIM / "web" / "data"
sys.path.insert(0, str(SIM / "scan"))
import where  # noqa: E402  (scan/where.py: the runs folder, conda, wherever they are)

SD = where.RUNS
SP = where.SPLAT
HABITAT_PY = where.CONDA / "envs/habitat/bin/python"
# Scanning needs the habitat env. Renaming, deleting and editing need only
# the standard library, and comparing only numpy + OpenCV: on a computer
# without Habitat those run on whatever python runs this.
PY = HABITAT_PY if HABITAT_PY.exists() else Path(sys.executable)
SPY = where.CONDA / "envs/splat/bin/python"
REGISTRY = WEB / "houses.json"
JOBS = WEB / "jobs"

sys.path.insert(0, str(HERE))

try:  # only the scanning steps use these (numpy, OpenCV, scipy, the scan tools)
    import numpy as np
    from scan_layout import BLOB, turn, unturn  # noqa: E402
except ImportError:
    pass


# ---------------------------------------------------------------------------
# The registry (web/data/houses.json) and the job's own state file

def registry(change=None):
    """Read the houses (and, with `change`, change them) under a lock."""
    with open(REGISTRY, "r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        houses = json.load(handle)

        if change:
            change(houses)
            handle.seek(0)
            handle.truncate()
            json.dump(houses, handle, indent=1)

        fcntl.flock(handle, fcntl.LOCK_UN)

    return houses


def house_of(houses, hid):
    return next(h for h in houses["houses"] if h["id"] == hid)


class Job:
    def __init__(self, name):
        self.path = JOBS / f"{name}.json"
        self.state = {"job": name, "started": time.time(), "state": "running", "step": "starting", "lines": []}
        JOBS.mkdir(parents=True, exist_ok=True)

    def say(self, line=None, **fields):
        if line:
            print(line, flush=True)
            self.state["lines"] = (self.state["lines"] + [line])[-12:]
        self.state.update(fields, updated=time.time())
        self.path.write_text(json.dumps(self.state))


def run(job, command, env=None, log_dir=None):
    """A long command, its progress (lab_scan.sh's step file) passed on."""
    job.say(f"$ {' '.join(str(c) for c in command)}")
    process = subprocess.Popen([str(c) for c in command], env={**os.environ, **(env or {})},
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(SIM))

    for line in process.stdout:
        line = line.rstrip()
        if line.startswith("===") or "FAILED" in line:
            job.say(line)
        if log_dir and (log_dir / "step").exists():
            job.say(step=(log_dir / "step").read_text().strip())

    if process.wait() != 0:
        raise RuntimeError(f"{command[0]} failed ({process.returncode})")


# ---------------------------------------------------------------------------
# Remap

def stamp_now():
    now = datetime.datetime.now()
    return now, now.strftime("%Y-%m-%d_%H%M")


def register(hid, entry):
    registry(lambda houses: house_of(houses, hid)["maps"].append(entry))


class Stopped(Exception):
    """A scan that ends early for a reason the person should read as it is."""

    def __init__(self, words, state="failed"):
        super().__init__(words)
        self.state = state


DOCKS = Path.home() / "habitat-data/versioned_data/hssd-hab/generated_navmeshes"


def dock_now(scene):
    """The dock as the Simulator window last placed it: plan metres (x, -z),
    the way it faces (radians), and when it was placed."""
    path = DOCKS / f"{scene}_dock.json"
    if not path.exists():
        return None
    dock = json.loads(path.read_text())
    x, _, z = dock["position"]
    return {"xy": [round(x, 3), round(-z, 3)], "heading": round(float(dock.get("heading", 0.0)), 4),
            "placed": dock.get("placed")}


def fly_and_build(job, scene, name, web, env, last="11"):
    """lab_scan.sh in three parts, so a scan can be checked before the drone
    takes off and stopped cleanly while it flies:

        1      the route: a room the drone cannot get into ends it here
        2      the flight: DELTA Home's "Finish now" (land, fly home, map what
               it saw) or "Cancel" (stop, keep nothing) reach the flight
               through the DELTA_FINISH file (delta/window/script.py)
        3..    the maps, from whatever was flown
    """
    log = SD / f"{name}_cost"
    log.mkdir(parents=True, exist_ok=True)
    finish = log / "finish"
    finish.unlink(missing_ok=True)
    shutil.rmtree(log / "live", ignore_errors=True)
    job.say(finish=str(finish), live=str(log / "live"))
    # DELTA_LIVE: the brain's own map and pose, once a second, for the
    # mission screen (delta/window/app.py _write_live).
    env = {**env, "DELTA_FINISH": str(finish), "DELTA_LIVE": str(log / "live")}
    scan = ["bash", HERE / "lab_scan.sh", scene, name, web]

    run(job, scan + ["1"], env={**env, "LAST": "1"}, log_dir=log)
    route = json.loads((SIM / "tests" / "scripts" / f"lab_{name}.json").read_text())
    stops = [s for s in route if str(s.get("label", "")).endswith(": drive")]
    if not stops:
        raise Stopped("The drone can't get into that room: there is no space in it wide enough for it to fly.")
    job.say(spots=len(stops))           # "Scanning spot 5 of 11" on the mission screen

    run(job, scan + ["2"], env={**env, "LAST": "2"}, log_dir=log)
    word = finish.read_text().strip() if finish.exists() else ""
    if word == "cancel":
        raise Stopped("Cancelled. Nothing was saved.", state="cancelled")
    if word == "finish":
        job.say("finished early: making the map from what it saw")

    run(job, scan + ["3"], env={**env, "LAST": last}, log_dir=log)


def remap_house(job, hid, version, label="", looking=()):
    houses = registry()
    house = house_of(houses, hid)
    now, stamp = stamp_now()
    name = f"lab_{hid}_{stamp}"
    web = f"maps/{hid}/{stamp}"
    dock = dock_now(house["scene"])
    if dock:
        dock["on_dock"] = True          # flown with the drone ON the dock (sim.World.on_dock)
    job.say(f"whole house {house['name']} ({version or 'original'}) -> {web}", step="route", map=web, run=name)
    fly_and_build(job, house["scene"], name, web, {"HSSD_VERSION": version})
    register(hid, {"id": stamp, "name": label or "Whole home", "folder": web,
                   "when": now.isoformat(timespec="seconds"), "version": version, "scope": "whole house",
                   "run": name, "splat": f"raw-{name}.splat", "things": f"things-{name}.npz",
                   "cameras": f"data-{name}/cameras.npz", "drone": name, "dock": dock,
                   "looking_for": list(looking)})
    job.say("map ready", state="done", step="done", map_id=stamp)


def new_environment(job, hid, scene, label, about, looking=()):
    """DELTA Home's "Create a new environment": the drone put down in a house
    it has never seen (the Simulator's place `scene`). The environment is
    registered at once, readied for the Simulator window if it never was
    (its plan, furniture, pictures from above), then flown whole."""
    job.say(f"new environment {label!r} in {scene} as {hid}", step="starting", house=hid)

    def change(houses):
        if not any(h["id"] == hid for h in houses["houses"]):
            houses["houses"].append({"id": hid, "name": label, "about": about, "scene": scene, "maps": [],
                                     "current": "", "versions": [{"id": "", "name": "original", "saved": None,
                                                                  "note": "the house as HSSD made it"}]})
    registry(change)

    if not (WEB / "lab" / scene / "plan.json").exists():
        for step in ("plan", "objects", "photos"):
            job.say(f"readying {scene} for the Simulator: {step}")
            got = subprocess.run([str(PY), str(HERE / "house_lab.py"), step, scene], cwd=str(SIM),
                                 capture_output=True, text=True,
                                 env={**os.environ, "GALLIUM_DRIVER": "d3d12", "MESA_LOADER_DRIVER_OVERRIDE": "d3d12"})
            if got.returncode != 0:   # the scan does not need it; the Simulator window does
                job.say(f"  could not ready it ({step}): {(got.stderr or got.stdout).strip()[-200:]}")
                break

    remap_house(job, hid, "", "First scan", looking)


def dock_pose(house, first=None):
    """EXAMINER: where the dock really stands and which way the drone faces
    on it, from the first line of a flight of this house -- `first`'s own
    if it has one (the dock can be moved in the Simulator window)."""
    for entry in ([first] if first else []) + house["maps"]:
        truth = SD / entry["run"] / "record" / "truth.jsonl"
        if truth.exists():
            first = json.loads(truth.open().readline())
            return np.array([first["lens"][0], -first["lens"][2]]), math.radians(90.0 + first["heading"])

    raise RuntimeError("no flight of this house on disk to find its dock from")


def to_drone(xy, placed):
    """The map's metres back into the drone's own frame (scan_flat's own_spot, undone)."""
    return turn(np.asarray(xy, float) - placed["start"], placed["angle"])


def inside_mask(points, loop, grain=0.02):
    """Which points (x, y) fall inside the outline."""
    import cv2

    loop = np.asarray(loop, float)
    low = loop.min(axis=0) - grain
    size = np.ceil((loop.max(axis=0) - low) / grain).astype(int) + 2
    sheet = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(sheet, [np.round((loop - low) / grain).astype(np.int32)], 1)
    cell = np.floor((points - low) / grain).astype(int)
    ok = (cell[:, 0] >= 0) & (cell[:, 0] < size[0]) & (cell[:, 1] >= 0) & (cell[:, 1] < size[1])
    out = np.zeros(len(points), bool)
    out[ok] = sheet[cell[ok, 1], cell[ok, 0]] > 0

    return out


def inside_any(points, loops):
    """Which points fall inside any of the outlines."""
    out = np.zeros(len(points), bool)
    for loop in loops:
        out |= inside_mask(points, loop)
    return out


def splice(job, base, room_run, loops_drone, name):
    """The room's new scan and sightings laid into the base's, in the drone's frame."""
    old = np.fromfile(SP / base["splat"], dtype=BLOB)
    new = np.fromfile(SP / f"raw-{room_run}.splat", dtype=BLOB)
    gone = inside_any(old["p"][:, :2].astype(float), loops_drone)
    come = inside_any(new["p"][:, :2].astype(float), loops_drone)
    np.concatenate([old[~gone], new[come]]).tofile(SP / f"raw-{name}.splat")
    job.say(f"scan spliced: {gone.sum():,} old blobs over the room out, {come.sum():,} new in")

    a, b = np.load(SP / base["things"]), np.load(SP / f"things-{room_run}.npz")
    words = [str(w) for w in a["words"]]
    relabel = np.array([words.index(str(w)) for w in b["words"]])

    def middles(z):
        order = np.argsort(z["owner"], kind="stable")
        owner, points = z["owner"][order], z["points"][order]
        starts = np.searchsorted(owner, np.arange(len(z["label"]) + 1))
        mid = np.array([np.median(points[starts[k]:starts[k + 1], :2], axis=0) if starts[k + 1] > starts[k]
                        else [np.nan, np.nan] for k in range(len(z["label"]))])
        return mid

    keep_a = ~inside_any(np.nan_to_num(middles(a), nan=1e6), loops_drone)
    keep_b = inside_any(np.nan_to_num(middles(b), nan=1e6), loops_drone)
    new_id_a = np.cumsum(keep_a) - 1
    new_id_b = np.cumsum(keep_b) - 1 + keep_a.sum()
    pa, pb = keep_a[a["owner"]], keep_b[b["owner"]]
    np.savez_compressed(SP / f"things-{name}.npz",
                        points=np.concatenate([a["points"][pa], b["points"][pb]]),
                        owner=np.concatenate([new_id_a[a["owner"][pa]], new_id_b[b["owner"][pb]]]).astype(np.int32),
                        label=np.concatenate([a["label"][keep_a], relabel[b["label"][keep_b]]]).astype(np.int16),
                        conf=np.concatenate([a["conf"][keep_a], b["conf"][keep_b]]),
                        picture=np.concatenate([a["picture"][keep_a], b["picture"][keep_b] + int(a["picture"].max()) + 1]),
                        words=a["words"])
    job.say(f"sightings spliced: {(~keep_a).sum()} old ones in the room out, {keep_b.sum()} new in")

    ca, cb = np.load(SP / base["cameras"]), np.load(SP / f"data-{room_run}" / "cameras.npz")
    (SP / f"data-{name}").mkdir(parents=True, exist_ok=True)
    np.savez(SP / f"data-{name}" / "cameras.npz", frames=np.r_[ca["frames"], cb["frames"]], K=ca["K"],
             width=ca["width"], height=ca["height"], c2w_brain=np.r_[ca["c2w_brain"], cb["c2w_brain"]],
             record=ca["record"])


def remap_room(job, hid, version, base_id, room_name, label="", looking=()):
    remap_area(job, hid, version, base_id, {"rooms": [room_name]}, label, looking)


def area_loops(house, base, details, ask):
    """What DELTA Home asked to scan, as outlines in the drone's own frame,
    and what to call it. `ask` is one of:

        {"rooms": ["Kitchen", "Hall"]}        rooms of the base map, by name
        {"loops": [[[x, y], ...]], "name": "Drawn area"}
                                              outlines in the base map's metres
                                              (a drawn region, the space round
                                              an object or a spot)
        {"again": MAP_ID}                     the area an earlier scan covered
    """
    placed = details["placed"]

    if ask.get("rooms"):
        rooms = [next(r for r in details["rooms"] if r["name"] == name) for name in ask["rooms"]]
        return [to_drone(r["outline"] or r["corners"], placed) for r in rooms], ", ".join(ask["rooms"]), "room"

    if ask.get("again"):
        earlier = next(m for m in house["maps"] if m["id"] == ask["again"])
        theirs = json.loads((WEB / earlier["folder"] / "map.json").read_text())["placed"]
        loops = earlier.get("areas") or ([earlier["area"]] if earlier.get("area") else [])
        if not loops:
            raise Stopped("That scan covered the whole home: choose \"Entire environment\" instead.")
        return [to_drone(loop, theirs) for loop in loops], earlier.get("name") or "Earlier area", "area"

    return [to_drone(loop, placed) for loop in ask["loops"]], ask.get("name") or "Chosen area", "area"


def remap_area(job, hid, version, base_id, ask, label="", looking=()):
    houses = registry()
    house = house_of(houses, hid)
    base = next(m for m in house["maps"] if m["id"] == base_id)
    details = json.loads((WEB / base["folder"] / "map.json").read_text())
    loops_drone, title, kind = area_loops(house, base, details, ask)

    # An area is laid into the map it came from, in that flight's own frame:
    # the drone must start where that flight started.
    if dock_moved(house, base):
        raise Stopped("That scan was flown from another starting spot than the drone's dock now, "
                      "so the area can't be laid into it. Scan the entire environment instead.")

    # EXAMINER: the outlines in Habitat's metres, for the pilot's script.
    dock_xy, dock_turn = dock_pose(house, base)
    habitat = [unturn(loop, dock_turn) + dock_xy for loop in loops_drone]
    now, stamp = stamp_now()
    name = f"lab_{hid}_{stamp}"
    room_run = f"{name}_room"
    room_file = SIM / "tests" / "scripts" / f"lab_{room_run}_outline.json"
    room_file.write_text(json.dumps({"name": title, "loops": [[[float(x), float(-y)] for x, y in loop]
                                                              for loop in habitat]}))
    job.say(f"{title} of {house['name']} ({version or 'original'}), from the map of {base_id}", step="route",
            run=room_run)

    fly_and_build(job, house["scene"], room_run, f"maps/{hid}/{stamp}_room",
                  {"HSSD_VERSION": version, "ROOM": str(room_file)}, last="9")

    job.say("splicing the area into the map", step="splice")
    splice(job, base, room_run, loops_drone, name)
    run(job, [SPY, SIM / "scan" / "splat_depths.py", SP / f"raw-{name}.splat", SP / f"data-{name}" / "cameras.npz",
              SP / f"depths-{name}.npz"])

    web = WEB / "maps" / hid / stamp
    web.mkdir(parents=True, exist_ok=True)
    if (WEB / base["folder"] / "views").exists():
        shutil.copytree(WEB / base["folder"] / "views", web / "views", dirs_exist_ok=True)
        shutil.copy(WEB / base["folder"] / "views.json", web / "views.json")

    job.say("making the maps again", step="maps")
    run(job, [PY, HERE / "scan_flat.py", "--splat", SP / f"raw-{name}.splat", "--drone",
              SIM / "viewer" / "data" / base["drone"], "--web", web, "--depths", SP / f"depths-{name}.npz",
              "--things", SP / f"things-{name}.npz", "--skip", "pictures"])
    flight_path(SP / f"data-{room_run}" / "cameras.npz", web)
    areas = [area_of(web, loop) for loop in loops_drone]
    register(hid, {"id": stamp, "name": label or title, "folder": f"maps/{hid}/{stamp}",
                   "when": now.isoformat(timespec="seconds"),
                   "version": version, "scope": f"{kind}: {title}", "base": base_id, "run": room_run,
                   "splat": f"raw-{name}.splat", "things": f"things-{name}.npz",
                   "cameras": f"data-{name}/cameras.npz", "drone": base["drone"],
                   "area": areas[0], "areas": areas, "looking_for": list(looking),
                   "dock": base.get("dock") or dock_now(house["scene"])})
    job.say("map ready", state="done", step="done", map_id=stamp)


def dock_moved(house, entry):
    """Does the drone start somewhere else now than on this map's flight?
    The dock placed again since, or a map flown before the drone started ON
    its dock (it stood about 2 m away then: sim.World.on_dock)."""
    now = dock_now(house["scene"])
    if not now:
        return False
    if not (entry.get("dock") or {}).get("on_dock"):
        return True
    if entry.get("dock"):
        then = entry["dock"]
        return (math.hypot(now["xy"][0] - then["xy"][0], now["xy"][1] - then["xy"][1]) > 0.05
                or abs(math.remainder(now["heading"] - then["heading"], math.tau)) > 0.03)
    # Maps made before maps kept their dock: moved if placed after the flight.
    return bool(now["placed"]) and now["placed"] > entry["when"]


def flight_path(cameras_file, folder):
    """The way THIS flight went, for a part scan's map: scan_flat gives a
    spliced map the base flight's path (it reads the base's export), so it
    is put right here from the part flight's own camera poses (the brain's
    c2w, never the true ones), placed like the new map."""
    cameras = np.load(cameras_file)
    order = np.argsort(cameras["frames"])
    xy = cameras["c2w_brain"][order, :2, 3].astype(float)
    details_file = Path(folder) / "map.json"
    details = json.loads(details_file.read_text())
    placed = details["placed"]
    details["path"] = np.round(unturn(xy, placed["angle"]) + placed["start"], 3).tolist()
    details_file.write_text(json.dumps(details))


def fix_path(hid, map_id):
    """flight_path for a part scan registered before maps had their own."""
    entry = next(m for m in house_of(registry(), hid)["maps"] if m["id"] == map_id)
    flight_path(SP / f"data-{entry['run']}" / "cameras.npz", WEB / entry["folder"])
    print(json.dumps({"ok": True}))


def area_of(folder, loop_drone):
    """The remapped room's outline in the new map's own metres, for the
    viewer to draw (the new map is turned by its own walls, scan_flat)."""
    placed = json.loads((Path(folder) / "map.json").read_text())["placed"]
    return np.round(unturn(np.asarray(loop_drone, float), placed["angle"]) + placed["start"], 3).tolist()


def mark_area(hid, map_id):
    """area_of for a room map registered before maps kept it."""
    def change(houses):
        house = house_of(houses, hid)
        entry = next(m for m in house["maps"] if m["id"] == map_id)
        base = next(m for m in house["maps"] if m["id"] == entry["base"])
        details = json.loads((WEB / base["folder"] / "map.json").read_text())
        room = next(r for r in details["rooms"] if r["name"] == entry["scope"].split(": ", 1)[1])
        entry["area"] = area_of(WEB / entry["folder"], to_drone(room["outline"], details["placed"]))
    registry(change)


# ---------------------------------------------------------------------------
# Compare and save (quick)

def compare(hid, a, b, least=0.3):
    house = house_of(registry(), hid)
    first = next(m for m in house["maps"] if m["id"] == a)
    second = next(m for m in house["maps"] if m["id"] == b)
    folder = f"compare/{hid}/{a}__{b}__{int(round(least * 100))}cm"
    subprocess.run([str(PY), str(HERE / "map_compare.py"), str(WEB / first["folder"]), str(WEB / second["folder"]),
                    str(WEB / folder), "--least", str(least)], check=True, cwd=str(SIM), stdout=subprocess.DEVNULL)
    print(json.dumps({"folder": folder}))


def rename(hid, map_id, label):
    """The name the user gave a scan."""
    def change(houses):
        next(m for m in house_of(houses, hid)["maps"] if m["id"] == map_id)["name"] = label.strip()[:60]
    registry(change)
    print(json.dumps({"ok": True}))


def use_layout(hid, version):
    """The layout (saved version) the Simulator window puts the house in:
    DELTA Home's next scan flies in it."""
    def change(houses):
        house = house_of(houses, hid)
        if version and not any(v["id"] == version for v in house["versions"]):
            raise KeyError(version)
        house["current"] = version
    registry(change)
    print(json.dumps({"ok": True}))


def hide(hid, map_id):
    """A scan taken off DELTA Home's list. Its files stay; the entry moves
    to the house's "hidden" list, so it can be put back by hand."""
    def change(houses):
        house = house_of(houses, hid)
        entry = next(m for m in house["maps"] if m["id"] == map_id)
        house["maps"].remove(entry)
        house.setdefault("hidden", []).append(entry)
    registry(change)
    print(json.dumps({"ok": True}))


TRASH = WEB / "trash"


def to_trash(folder, stamp):
    """A map's folder (and its .splat beside it) into web/data/trash: off
    every list, its files kept, so a delete can still be undone by hand."""
    for path in (WEB / folder, WEB / f"{folder}.splat"):
        if path.exists():
            where = TRASH / stamp / folder
            where.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(where.parent / path.name))


def delete_scan(hid, map_id):
    """DELTA Home's "Delete scan": off the environment's list, its map files
    to the trash. The flight's own recordings (~/delta-speedtest) stay."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    gone = {}

    def change(houses):
        house = house_of(houses, hid)
        entry = next(m for m in house["maps"] if m["id"] == map_id)
        house["maps"].remove(entry)
        house.setdefault("deleted", []).append({**entry, "deleted": stamp})
        gone.update(entry)
    registry(change)
    to_trash(gone["folder"], stamp)
    print(json.dumps({"ok": True}))


def delete_house(hid):
    """DELTA Home's "Delete environment": every scan of it to the trash and
    the environment off the lists (DELTA Home's and the Simulator's)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    gone = {}

    def change(houses):
        house = house_of(houses, hid)
        houses["houses"].remove(house)
        houses.setdefault("deleted", []).append({**house, "deleted": stamp})
        gone.update(house)
    registry(change)
    for entry in gone["maps"]:
        to_trash(entry["folder"], stamp)
    print(json.dumps({"ok": True}))


def add_house(job, hid, scene, label):
    """A house from HSSD's catalogue into the Simulator: its plan, its
    furniture and Habitat's pictures from above (needs the simulator, a few
    minutes). It starts with no scans: the drone has never seen it."""
    job.say(f"adding {scene} as {hid}", state="running", step="plan", house=hid, kind="add house")
    try:
        for step in ("plan", "objects", "photos"):
            job.say(step=step)
            got = subprocess.run([str(PY), str(HERE / "house_lab.py"), step, scene], cwd=str(SIM),
                                 capture_output=True, text=True,
                                 env={**os.environ, "GALLIUM_DRIVER": "d3d12", "MESA_LOADER_DRIVER_OVERRIDE": "d3d12"})
            if got.returncode != 0:
                raise RuntimeError((got.stderr or got.stdout).strip().splitlines()[-1])

        def change(houses):
            if not any(h["id"] == hid for h in houses["houses"]):
                houses["houses"].append({"id": hid, "name": label, "scene": scene, "maps": [], "current": "",
                                         "versions": [{"id": "", "name": "original", "saved": None,
                                                       "note": "the house as HSSD made it"}]})
        registry(change)
        job.say("house ready", state="done", step="done")
    except Exception as error:
        job.say(f"FAILED: {error}", state="failed", message="Could not prepare that house.")
        raise


def save(hid, edit_file):
    house = house_of(registry(), hid)
    edit = json.loads(Path(edit_file).read_text())
    got = subprocess.run([str(PY), str(HERE / "house_lab.py"), "save", house["scene"], edit_file],
                         check=True, capture_output=True, text=True, cwd=str(SIM))
    made = json.loads(got.stdout.strip().splitlines()[-1])
    entry = {"id": made["version"], "name": edit.get("name") or made["version"],
             "saved": datetime.datetime.now().isoformat(timespec="seconds"), "base": edit.get("base", ""),
             "note": edit.get("note", ""), "objects": made["objects"], "changes": edit.get("changes", {})}
    registry(lambda houses: house_of(houses, hid)["versions"].append(entry))
    print(json.dumps(entry))


def edit_house(hid, label, about):
    """DELTA Home: an environment's name and description."""
    def change(houses):
        house = house_of(houses, hid)
        if label.strip():
            house["name"] = label.strip()[:60]
        house["about"] = about.strip()[:200]
    registry(change)
    print(json.dumps({"ok": True}))


def main(args):
    looking = [k for k in args.looking.split(",") if k]

    if args.what in ("remap", "newenv"):
        job = Job(args.job or f"{args.house}_{int(time.time())}")
        job.say(house=args.house, kind=f"remap {args.scope}", room=args.room, version=args.version,
                looking=looking)
        try:
            if args.what == "newenv":
                new_environment(job, args.house, args.scene, args.name, args.about, looking)
            elif args.scope == "house":
                remap_house(job, args.house, args.version, args.name, looking)
            elif args.scope == "area":
                remap_area(job, args.house, args.version, args.base, json.loads(Path(args.area).read_text()),
                           args.name, looking)
            else:
                remap_room(job, args.house, args.version, args.base, args.room, args.name, looking)
        except Stopped as stop:  # said to the person as it is
            job.say(str(stop), state=stop.state, message=str(stop))
            sys.exit(1)
        except Exception as error:  # the page shows it
            job.say(f"FAILED: {error}", state="failed", message="Something went wrong while making the map.")
            raise
    elif args.what == "current":
        use_layout(args.house, args.version)
    elif args.what == "hide":
        hide(args.house, args.a)
    elif args.what == "addhouse":
        add_house(Job(args.job or f"add_{int(time.time())}"), args.house, args.scene, args.name)
    elif args.what == "compare":
        compare(args.house, args.a, args.b, args.least)
    elif args.what == "rename":
        rename(args.house, args.a, args.name)
    elif args.what == "edithouse":
        edit_house(args.house, args.name, args.about)
    elif args.what == "path":
        fix_path(args.house, args.a)
    elif args.what == "delete":
        delete_scan(args.house, args.a)
    elif args.what == "deletehouse":
        delete_house(args.house)
    elif args.what == "area":
        mark_area(args.house, args.a)
    elif args.what == "save":
        save(args.house, args.edit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["remap", "newenv", "compare", "save", "area", "rename", "current", "hide",
                                         "addhouse", "edithouse", "delete", "deletehouse", "path"])
    parser.add_argument("--house", required=True)
    parser.add_argument("--scene", help="addhouse / newenv: the HSSD scene")
    parser.add_argument("--about", default="", help="newenv / edithouse: the environment's description")
    parser.add_argument("--looking", default="", help="remap / newenv: kinds of object asked for, comma separated")
    parser.add_argument("--area", help="remap --scope area: a JSON file, area_loops()'s `ask`")
    parser.add_argument("--version", default="")
    parser.add_argument("--scope", choices=["house", "room", "area"], default="house")
    parser.add_argument("--base")
    parser.add_argument("--room")
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--least", type=float, default=0.3, help="compare: m, differences under this not shown")
    parser.add_argument("--edit")
    parser.add_argument("--job")
    parser.add_argument("--name", default="", help="remap / rename: the name the user gave the scan")
    main(parser.parse_args())
