"""The House lab's jobs: remap a house or one room, compare two maps, save a
version of a house. Run by web/serve.py, one job at a time (one simulator,
one GPU); each job writes its state to web/data/jobs/JOB.json as it goes.

    remap --house h4 --version V --scope house                whole house, ~40 min
    remap --house h4 --version V --scope room --base MAP --room NAME
                                                              one room, ~15-20 min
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

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
WEB = SIM / "web" / "data"
SD = Path.home() / "delta-speedtest"
SP = SD / "splat"
PY = Path.home() / "miniconda3/envs/habitat/bin/python"
SPY = Path.home() / "miniconda3/envs/splat/bin/python"
REGISTRY = WEB / "houses.json"
JOBS = WEB / "jobs"

sys.path.insert(0, str(HERE))

from scan_layout import BLOB, turn, unturn  # noqa: E402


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
    job.say(finish=str(finish))
    env = {**env, "DELTA_FINISH": str(finish)}
    scan = ["bash", HERE / "lab_scan.sh", scene, name, web]

    run(job, scan + ["1"], env={**env, "LAST": "1"}, log_dir=log)
    route = json.loads((SIM / "tests" / "scripts" / f"lab_{name}.json").read_text())
    stops = [s for s in route if str(s.get("label", "")).endswith(": drive")]
    if not stops:
        raise Stopped("The drone can't get into that room: there is no space in it wide enough for it to fly.")

    run(job, scan + ["2"], env={**env, "LAST": "2"}, log_dir=log)
    if finish.exists() and finish.read_text().strip() == "cancel":
        raise Stopped("Cancelled. Nothing was saved.", state="cancelled")
    if finish.exists():
        job.say("finished early: making the map from what it saw")

    run(job, scan + ["3"], env={**env, "LAST": last}, log_dir=log)


def remap_house(job, hid, version, label=""):
    houses = registry()
    house = house_of(houses, hid)
    now, stamp = stamp_now()
    name = f"lab_{hid}_{stamp}"
    web = f"maps/{hid}/{stamp}"
    dock = dock_now(house["scene"])
    job.say(f"whole house {house['name']} ({version or 'original'}) -> {web}", step="route", map=web, run=name)
    fly_and_build(job, house["scene"], name, web, {"HSSD_VERSION": version})
    register(hid, {"id": stamp, "name": label or "Whole home", "folder": web,
                   "when": now.isoformat(timespec="seconds"), "version": version, "scope": "whole house",
                   "run": name, "splat": f"raw-{name}.splat", "things": f"things-{name}.npz",
                   "cameras": f"data-{name}/cameras.npz", "drone": name, "dock": dock})
    job.say("map ready", state="done", step="done", map_id=stamp)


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


def splice(job, base, room_run, loop_drone, name):
    """The room's new scan and sightings laid into the base's, in the drone's frame."""
    old = np.fromfile(SP / base["splat"], dtype=BLOB)
    new = np.fromfile(SP / f"raw-{room_run}.splat", dtype=BLOB)
    gone = inside_mask(old["p"][:, :2].astype(float), loop_drone)
    come = inside_mask(new["p"][:, :2].astype(float), loop_drone)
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

    keep_a = ~inside_mask(np.nan_to_num(middles(a), nan=1e6), loop_drone)
    keep_b = inside_mask(np.nan_to_num(middles(b), nan=1e6), loop_drone)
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


def remap_room(job, hid, version, base_id, room_name, label=""):
    houses = registry()
    house = house_of(houses, hid)
    base = next(m for m in house["maps"] if m["id"] == base_id)
    details = json.loads((WEB / base["folder"] / "map.json").read_text())
    room = next(r for r in details["rooms"] if r["name"] == room_name)
    placed = details["placed"]
    loop_drone = to_drone(room["outline"], placed)

    # A room is laid into the map it came from, in that flight's own frame:
    # the drone must start where that flight started.
    if dock_moved(house, base):
        raise Stopped("The dock was moved since that scan, so the room can't be laid into it. "
                      "Scan the whole home instead.")

    # EXAMINER: the room's outline in Habitat's metres, for the pilot's script.
    dock_xy, dock_turn = dock_pose(house, base)
    habitat = unturn(loop_drone, dock_turn) + dock_xy
    now, stamp = stamp_now()
    name = f"lab_{hid}_{stamp}"
    room_run = f"{name}_room"
    room_file = SIM / "tests" / "scripts" / f"lab_{room_run}_outline.json"
    room_file.write_text(json.dumps({"name": room_name, "loop": [[float(x), float(-y)] for x, y in habitat]}))
    job.say(f"{room_name} of {house['name']} ({version or 'original'}), from the map of {base_id}", step="route",
            run=room_run)

    fly_and_build(job, house["scene"], room_run, f"maps/{hid}/{stamp}_room",
                  {"HSSD_VERSION": version, "ROOM": str(room_file)}, last="9")

    job.say("splicing the room into the map", step="splice")
    splice(job, base, room_run, loop_drone, name)
    run(job, [SPY, SP / "splat_depths.py", SP / f"raw-{name}.splat", SP / f"data-{name}" / "cameras.npz",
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
    register(hid, {"id": stamp, "name": label or room_name, "folder": f"maps/{hid}/{stamp}",
                   "when": now.isoformat(timespec="seconds"),
                   "version": version, "scope": f"room: {room_name}", "base": base_id, "run": room_run,
                   "splat": f"raw-{name}.splat", "things": f"things-{name}.npz",
                   "cameras": f"data-{name}/cameras.npz", "drone": base["drone"],
                   "area": area_of(web, loop_drone), "dock": base.get("dock") or dock_now(house["scene"])})
    job.say("map ready", state="done", step="done", map_id=stamp)


def dock_moved(house, entry):
    """Has the dock been placed again since this map's flight?"""
    now = dock_now(house["scene"])
    if not now:
        return False
    if entry.get("dock"):
        then = entry["dock"]
        return (math.hypot(now["xy"][0] - then["xy"][0], now["xy"][1] - then["xy"][1]) > 0.05
                or abs(math.remainder(now["heading"] - then["heading"], math.tau)) > 0.03)
    # Maps made before maps kept their dock: moved if placed after the flight.
    return bool(now["placed"]) and now["placed"] > entry["when"]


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


def main(args):
    if args.what == "remap":
        job = Job(args.job or f"{args.house}_{int(time.time())}")
        job.say(house=args.house, kind=f"remap {args.scope}", room=args.room, version=args.version)
        try:
            if args.scope == "house":
                remap_house(job, args.house, args.version, args.name)
            else:
                remap_room(job, args.house, args.version, args.base, args.room, args.name)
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
    elif args.what == "area":
        mark_area(args.house, args.a)
    elif args.what == "save":
        save(args.house, args.edit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["remap", "compare", "save", "area", "rename", "current", "hide", "addhouse"])
    parser.add_argument("--house", required=True)
    parser.add_argument("--scene", help="addhouse: the HSSD scene")
    parser.add_argument("--version", default="")
    parser.add_argument("--scope", choices=["house", "room"], default="house")
    parser.add_argument("--base")
    parser.add_argument("--room")
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--least", type=float, default=0.3, help="compare: m, differences under this not shown")
    parser.add_argument("--edit")
    parser.add_argument("--job")
    parser.add_argument("--name", default="", help="remap / rename: the name the user gave the scan")
    main(parser.parse_args())
