"""Serve the viewer and the House lab. Nothing but the standard library.

    python web/serve.py            then open http://localhost:8777
                                   (the lab: http://localhost:8777/lab.html)

The viewer is plain files: open it with any static server, or put the folder
on any web host. It does not need this script.

The House lab does: its buttons ask this script to run things on this
computer (tools/lab_jobs.py, tools/house_lab.py, run_drone.sh):

    GET  /api/state     the houses, their versions and maps, and what is running
    POST /api/save      {house, edit}                 a new version of a house
    POST /api/compare   {house, a, b, least}          compare two maps (differences under least m not shown)
    POST /api/remap     {house, version, scope, base, room}   fly and map again
    POST /api/open      {house, version}              the simulator window (drone at its dock),
                                                      its furniture following the editor live
    POST /api/live      {scene, base, objects, ...}   what the editor holds now (for that window)
    POST /api/stop      {}                            stop what the lab started
    POST /api/rename    {house, map, name}            the name the user gave a scan
    POST /api/hide      {house, map}                  a scan off the list (its files kept)
    POST /api/finish    {how: finish | cancel | pause | resume}
                                                      the running scan: come home and map what
                                                      it saw, stop and keep nothing, hold, go on
    POST /api/remap     {house, scope: area, base, area: {rooms | loops | again}, name, looking}
                                                      rescan part of an environment (DELTA Home)
    POST /api/newenv    {name, about, scene, looking} a new environment: the drone in a place it
                                                      has never been, flown whole
    POST /api/envedit   {house, name, about}          an environment's name and description
    POST /api/delete    {house, map}                  delete a scan (its files to web/data/trash)
    POST /api/deletehouse {house}                     delete an environment and all its scans (to the trash)
    POST /api/current   {house, version}              the layout the next scan flies in
    POST /api/dock      {house, xy, heading}          where the drone starts (plan metres, radians)
    POST /api/addhouse  {scene, name}                 a house from HSSD into the Simulator
    GET  /api/catalogue the HSSD houses not added yet
    GET  /api/live      the running scan's newest camera picture: which one, and its lidar ring
    GET  /api/live.jpg  that picture, as the flight writes it live (up to 10 a second)
    GET  /api/live.png  that picture from the flight's recording (older flights)
    GET  /api/livemap.png  the drone's own map as it flies (the brain's, in its own frame)

The app (home.html, what / opens) uses these: its scans, a new scan watched
live, find an object, compare two scans. It needs an account (web/account.py):

    POST /api/register  {name, email, password}      make an account
    POST /api/login     {email, password, keep}       sign in (a cookie)
    POST /api/logout    {}                            sign out
    GET  /api/me        who is signed in (401 if nobody)
    GET  /api/drone     the paired drone: connection, battery, temperatures,
                        CPU, the mission under way (running for, time left)
    GET  /api/drone/nearby                            a pretend Wi-Fi search for drones
    POST /api/drone/connect {ssid, name}              pair (the first time) and connect
    POST /api/drone/disconnect | /reconnect | /forget | /rename {name}

home.html sends you to login.html until you sign in. Deleting, editing an
environment, Pause/Return home/Cancel and the app's own scans need a sign-in;
a new scan from the app also needs the drone connected. The Simulator and the
House lab are the team's tools and stay open.

One simulator at a time: a remap or the window is refused while another
runs -- the lab's own, or a DELTA run started anywhere else on this computer.
"""

import argparse
import hashlib
import http.server
import json
import os
import shutil
import signal
import socketserver
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import account

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
TOOLS = SIM / "tools"
sys.path.insert(0, str(SIM / "scan"))
import where  # noqa: E402  (scan/where.py: conda, the runs folder, HSSD, wherever they are)

HABITAT_PY = where.CONDA / "envs/habitat/bin/python"
HAS_HABITAT = HABITAT_PY.exists()
# Renaming, deleting, editing (tools/lab_jobs.py) need only the standard
# library: without Habitat they run on this python.
PY = HABITAT_PY if HAS_HABITAT else Path(sys.executable)
DATA = HERE / "data"
SAMPLE = HERE / "sample"     # the sample houses, in git: a fresh clone starts with these
# What needs the simulator itself (Habitat, the HSSD houses, the scan tools).
NEEDS_HABITAT = {"/api/remap", "/api/newenv", "/api/addhouse", "/api/open", "/api/save", "/api/dock"}
SPEED = where.RUNS
BUSY = "run_drone|delta.window|scan_house|lab_scan|splat_train|render_views"

running = {"process": None, "what": None, "job": None, "since": None}
# The Simulator's 3D view, opened beside a scan once the drone has landed and
# the map is being made (the simulator itself is free then).
viewer = {"process": None, "house": None}
LANDED = {"depth", "export", "set", "train", "web", "greydep", "objects", "splice", "maps", "tidy"}


def conda_env():
    """What a process started from here needs that a login shell would give
    it: conda on the PATH, and (in WSL) Habitat drawing on the GPU."""
    env = {"PATH": f"{where.CONDA / 'condabin'}:{where.CONDA / 'bin'}:{os.environ.get('PATH', '')}"}
    if Path("/dev/dxg").exists():
        env.update(GALLIUM_DRIVER="d3d12", MESA_LOADER_DRIVER_OVERRIDE="d3d12")
    return env


def scan_needs(house=None):
    """What this computer lacks to scan (where.scan_missing), for the app
    to say before anything flies."""
    if not HAS_HABITAT:
        return ["the Habitat simulator: the `habitat` conda env (simulation/README.md, sections 3-6)"]
    return where.scan_missing(house["scene"] if house else None)


def area_needs(base):
    """An area is laid into the scan it came from, so that scan's working
    files must be on this computer (its flight's recording, its 3D scan, its
    sightings): a scan made elsewhere (the sample houses) has only its maps."""
    files = [SPEED / base.get("run", "?") / "record" / "truth.jsonl", where.SPLAT / base.get("splat", "?"),
             where.SPLAT / base.get("things", "?"), where.SPLAT / base.get("cameras", "?"),
             SIM / "viewer" / "data" / base.get("drone", "?")]
    return [str(f) for f in files if not f.exists()]


def can_scan(ask):
    """Refuse a scan this computer can't finish, saying why, before it flies."""
    houses = json.loads((DATA / "houses.json").read_text())["houses"]
    house = next((h for h in houses if h["id"] == ask.get("house")), None)
    missing = scan_needs(house or {"scene": ask.get("scene")})
    if missing:
        raise RuntimeError("to scan, this computer still needs " + "; ".join(missing))
    version = ask.get("version")
    if house and version is None:
        version = house.get("current") or ""
    if house and version and not (SCENES / f"{house['scene']}__{version}.scene_instance.json").exists():
        raise RuntimeError(f"the layout this house is set to in the Simulator ({version}) isn't on this "
                           "computer: pick another layout, or the original, in the Simulator first")
    if house and ask.get("scope") in ("room", "area"):
        base = next((m for m in house["maps"] if m["id"] == ask.get("base")), None)
        if base is not None and area_needs(base):
            raise RuntimeError("that scan was made on another computer, so only its maps are here, not the "
                               "flight's own files a part scan is laid into. Scan the entire environment "
                               "first; then you can rescan its rooms and areas.")


# The sample's docks as first shipped (e73454f): where the dock had been
# placed, not where the sample scans were flown from (the drone stood about
# 2 m off its dock then). A clone still holding one of these, untouched and
# with no scan of that house newer than the sample's, gets the corrected one.
OLD_SAMPLE_DOCKS = {
    "771e4085590e176181b2c07760ce51d9dbd674beaef5a390677d5c2d6d3d3645",   # 102816852
    "467f9cb58c97172154c14779cfe5b214192eac8fcc4886c0629c7d21512e6f01",   # 103997424_171030444
    "a8442f1116b9ad8b365d8441eec7d30ff02fe0dca5c928881e7507e359176bd2",   # 103997895_171031182
}


def stale_dock(path, houses, sample):
    if not path.name.endswith("_dock.json"):
        return False
    if hashlib.sha256(path.read_bytes()).hexdigest() not in OLD_SAMPLE_DOCKS:
        return False
    scene = path.name[: -len("_dock.json")]
    newest = lambda hs: max((m["when"] for h in hs if h["scene"] == scene for m in h["maps"]), default="")
    return newest(houses) <= newest(sample)


def sample_docks():
    """Sample scans copied here before the sample said where each was flown
    from (its dock, map entry "dock"): that is added, so their rooms can be
    rescanned once the dock is there."""
    path, sample = DATA / "houses.json", SAMPLE / "houses.json"
    if not (path.exists() and sample.exists()):
        return
    known = {(h["id"], m["id"]): m["dock"] for h in json.loads(sample.read_text())["houses"]
             for m in h["maps"] if m.get("dock")}
    houses = json.loads(path.read_text())
    added = 0
    for house in houses["houses"]:
        for scan in house["maps"]:
            if not scan.get("dock") and (house["id"], scan["id"]) in known:
                scan["dock"] = known[(house["id"], scan["id"])]
                added += 1
    if added:
        part = path.with_suffix(".part")
        part.write_text(json.dumps(houses, indent=1))
        os.replace(part, path)
        print(f"the sample scans' docks added to {added} scans", flush=True)


def hssd_extras():
    """The sample houses' saved layouts and docks (web/sample/hssd, made by
    tools/make_sample.py) into this computer's HSSD folder, where the
    simulator reads them -- only those it lacks, never over its own (but
    over a first-shipped sample dock: stale_dock)."""
    source = SAMPLE / "hssd"
    if not source.is_dir() or not (where.HSSD / "scenes-uncluttered").is_dir():
        return
    read = lambda p: json.loads(p.read_text())["houses"] if p.exists() else []
    houses, sample = read(DATA / "houses.json"), read(SAMPLE / "houses.json")
    added = 0
    for each in source.rglob("*"):
        to = where.HSSD / each.relative_to(source)
        if each.is_file() and (not to.exists() or stale_dock(to, houses, sample)):
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(each, to)
            added += 1
    if added:
        print(f"added {added} saved layouts and docks of the sample houses to {where.HSSD}", flush=True)


def seed():
    """A computer with no maps yet (a fresh clone): the sample houses are
    copied in from web/sample, so the app has homes and scans to show.
    A computer that has maps already (an older version, which had no
    sample) gets the sample houses it lacks: never over a file that is
    there, never a house it has deleted."""
    if not (DATA / "houses.json").exists():
        if SAMPLE.exists():
            shutil.copytree(SAMPLE, DATA, dirs_exist_ok=True, ignore=shutil.ignore_patterns("hssd"))
            print(f"no maps yet: copied the sample houses in from {SAMPLE}", flush=True)
        else:
            (DATA / "houses.json").write_text(json.dumps({"houses": []}))
        return

    if not (SAMPLE / "houses.json").exists():
        return
    mine = json.loads((DATA / "houses.json").read_text())
    gone = {d.get(key) for d in mine.get("deleted", []) if isinstance(d, dict) for key in ("id", "scene")}
    have = {h["id"] for h in mine["houses"]} | {h["scene"] for h in mine["houses"]}
    added = []
    for house in json.loads((SAMPLE / "houses.json").read_text())["houses"]:
        if house["id"] in have or house["scene"] in have or house["id"] in gone or house["scene"] in gone:
            continue
        for scan in house["maps"]:
            for part in (scan["folder"], scan["folder"] + ".splat"):
                if (SAMPLE / part).is_dir() and not (DATA / part).exists():
                    shutil.copytree(SAMPLE / part, DATA / part)
                elif (SAMPLE / part).is_file() and not (DATA / part).exists():
                    (DATA / part).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(SAMPLE / part, DATA / part)
        lab = SAMPLE / "lab"
        for each in lab.rglob("*") if lab.exists() else []:
            # Its plan and pictures, and the furniture pictures (shared, by name).
            inner = each.relative_to(lab).as_posix()
            shared = inner.startswith("sprites/") or "/" not in inner
            if each.is_file() and (inner.startswith(house["scene"]) or shared):
                to = DATA / "lab" / each.relative_to(lab)
                if not to.exists():
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(each, to)
        mine["houses"].append(house)
        added.append(house["name"])
    if added:
        (DATA / "houses.json").write_text(json.dumps(mine, indent=1))
        print(f"added the sample houses this computer lacked: {', '.join(added)}", flush=True)


_science = []


def science_py():
    """A python with numpy and OpenCV, which comparing two scans needs: the
    habitat env's if there is one, else this one, else python3 on the PATH."""
    if not _science:
        for each in (HABITAT_PY, Path(sys.executable), shutil.which("python3")):
            if each and Path(each).exists() and subprocess.run(
                    [str(each), "-c", "import numpy, cv2"], capture_output=True).returncode == 0:
                _science.append(Path(each))
                break
    return _science[0] if _science else None


class Adopted:
    """A job started by an earlier run of this server and still going: what
    the server needs of a Popen (poll, pid) for one it did not start."""

    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        try:
            stat = Path(f"/proc/{self.pid}/stat").read_text()
        except FileNotFoundError:
            return 0
        return 0 if stat.rsplit(") ", 1)[1].startswith("Z") else None


def adopt():
    """After a restart: a scan this server started before is still running
    (its jobs/JOB.json says so and its lab_jobs.py is alive): carry on
    following it, so the app's mission screen and Cancel keep working."""
    for path in sorted((DATA / "jobs").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            job = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(job, dict) or job.get("state") != "running" or not job.get("job"):
            continue
        found = subprocess.run(["pgrep", "-f", f"lab_jobs.py .*--job {job['job']}"],
                               capture_output=True, text=True).stdout.split()
        if not found:
            continue
        kind = job.get("kind", "")
        what = (f"adding a house: {job.get('house')}" if kind.startswith("add")
                else f"remapping {job.get('house')}: " + ("the whole house" if "house" in kind else "an area"))
        running.update(process=Adopted(min(int(p) for p in found)), what=what, job=job["job"],
                       since=job.get("started"))
        print(f"following {job['job']} again ({what})", flush=True)
        return


def landed():
    """A scan is running, and past its flight: the drone is on its dock."""
    process = running["process"]
    path = job_file()
    if process is None or process.poll() is not None or path is None or not path.exists():
        return False
    return str(running["what"]).startswith("remapping") and json.loads(path.read_text()).get("step") in LANDED


def others_running():
    """A DELTA run this lab did not start (the user's own, or a test)."""
    found = subprocess.run(["pgrep", "-af", BUSY], capture_output=True, text=True).stdout.splitlines()
    mine = running["process"].pid if running["process"] and running["process"].poll() is None else None
    return [line for line in found if "pgrep" not in line and (mine is None or not line.startswith(f"{mine} "))]


def state():
    process = running["process"]
    alive = process is not None and process.poll() is None
    job = None

    if running["job"] and (DATA / "jobs" / f"{running['job']}.json").exists():
        job = json.loads((DATA / "jobs" / f"{running['job']}.json").read_text())

    houses = json.loads((DATA / "houses.json").read_text())

    seeing = viewer["process"] is not None and viewer["process"].poll() is None
    return {"houses": houses,
            "docks": {h["id"]: dock_of(h["scene"]) for h in houses["houses"]},
            "running": {"what": running["what"], "alive": alive, "since": running["since"], "job": job},
            "viewer": {"alive": seeing, "house": viewer["house"] if seeing else None},
            "habitat": HAS_HABITAT,
            "scan_needs": scan_needs(),
            "elsewhere": [] if alive or seeing else others_running()[:3]}


# ---------------------------------------------------------------------------
# The dock: where the drone starts, and the way it faces (SCENE_dock.json,
# beside the house's navmesh; delta/sim.py reads it). Plan metres: x, -z.

DOCKS = where.HSSD / "generated_navmeshes"
SCENES = where.HSSD / "scenes-uncluttered"


def dock_of(scene):
    path = DOCKS / f"{scene}_dock.json"
    if not path.exists():
        return None
    dock = json.loads(path.read_text())
    x, _, z = dock["position"]
    return {"xy": [x, -z], "heading": dock.get("heading", 0.0), "placed": dock.get("placed")}


def place_dock(scene, xy, heading):
    path = DOCKS / f"{scene}_dock.json"
    dock = json.loads(path.read_text()) if path.exists() else {}
    floor = dock.get("position", [0, None, 0])[1]
    if floor is None:
        floor = json.loads((DATA / "lab" / scene / "plan.json").read_text()).get("floor", 0.0)
    dock.update(position=[float(xy[0]), float(floor), -float(xy[1])], heading=float(heading),
                placed=time.strftime("%Y-%m-%dT%H:%M:%S"))
    part = path.with_suffix(".part")
    part.write_text(json.dumps(dock))
    os.replace(part, path)
    return dock_of(scene)


def catalogue():
    """HSSD houses not yet in the Simulator, for "Add a house"."""
    have = {h["scene"] for h in json.loads((DATA / "houses.json").read_text())["houses"]}
    names = sorted(p.name.split(".")[0] for p in SCENES.glob("*.scene_instance.json") if "__" not in p.name)
    return {"scenes": [n for n in names if n not in have]}


def job_file():
    return DATA / "jobs" / f"{running['job']}.json" if running["job"] else None


def finish(how):
    """DELTA Home's Finish now / Cancel for the running scan. While the drone
    flies, a word in the flight's DELTA_FINISH file (it lands and comes home
    for "finish", stops for "cancel", and the user's own maps are put back
    either way, as run_keep.sh does). Before it flies, or while the map is
    being made, Cancel stops everything at once."""
    process = running["process"]
    path = job_file()
    if process is None or process.poll() is not None or path is None or not path.exists():
        raise RuntimeError("no scan is running")
    job = json.loads(path.read_text())
    step = job.get("step")

    if step == "fly" and job.get("finish"):
        Path(job["finish"]).write_text(how)
        return {"asked": how}

    if how != "cancel":
        return {"asked": f"nothing to {how}: the drone is not flying"}

    os.killpg(process.pid, signal.SIGTERM)
    job.update(state="cancelled", message="Cancelled. Nothing was saved.")
    path.write_text(json.dumps(job))
    return {"asked": "cancel"}


def live_dir():
    """The running scan's flight recording: where its camera pictures land."""
    if not running["job"]:
        return None
    path = DATA / "jobs" / f"{running['job']}.json"
    run = json.loads(path.read_text()).get("run") if path.exists() else None
    return SPEED / run / "record" / "frames" if run else None


def newest_frame():
    """The newest picture the flight wrote that is surely whole (the one
    before the newest: the newest may still be being written)."""
    folder = live_dir()
    if folder is None or not folder.exists():
        return None, 0
    names = sorted(name for name in os.listdir(folder) if name.endswith(".npz"))
    if not names:
        return None, 0
    return folder / names[-2 if len(names) > 1 else -1], len(names)


def npz_part(file, key):
    """One array's raw bytes out of an .npz, with no numpy (the server runs on
    the system python): the .npy header is skipped by hand."""
    with zipfile.ZipFile(file) as bundle:
        data = bundle.read(f"{key}.npy")
    if data[6] == 1:
        start = 10 + struct.unpack("<H", data[8:10])[0]
    else:
        start = 12 + struct.unpack("<I", data[8:12])[0]
    return data[start:]


def live_frame(key):
    file, _ = newest_frame()
    if file is None:
        return None
    try:
        return npz_part(file, key)
    except Exception:  # half written after all: the page asks again
        return None


def live_map_dir():
    """Where the flight writes the brain's own map and pose once a second
    (DELTA_LIVE, delta/window/app.py _write_live)."""
    path = job_file()
    if path is None or not path.exists():
        return None
    live = json.loads(path.read_text()).get("live")
    return Path(live) if live else None


def live_facts():
    """What the drone sees now: which picture, its lidar ring (360 ranges,
    one a degree), and where the drone believes it is on its own map, for
    the app's mission screen."""
    facts = {"frame": None}
    folder = live_map_dir()
    if folder is not None and (folder / "live.json").exists():
        try:
            facts["map"] = json.loads((folder / "live.json").read_text())
        except Exception:  # being replaced: the page asks again
            pass

    # The flight writes its own live picture (cam.jpg, up to 10 a second):
    # no need to dig in the recording.
    # Which picture: the file's own time (it changes up to 10 times a second,
    # live.json only 5).
    got = facts.get("map") or {}
    if got.get("cam"):
        try:
            written = (folder / "cam.jpg").stat()
        except OSError:  # not yet, or being swapped
            written = None
        if written is not None:
            facts.update(frame=f"cam{written.st_mtime_ns}", camera="jpg", lidar=got.get("lidar"),
                         age=round(time.time() - written.st_mtime, 1))
            got.pop("lidar", None)
            return facts

    file, count = newest_frame()
    if file is None:
        return facts
    try:
        ranges = struct.unpack("<360f", npz_part(file, "lidar")[:1440])
    except Exception:
        return facts
    facts.update(frame=file.stem, count=count, lidar=[round(r, 2) if r == r else 0 for r in ranges],
                 age=round(time.time() - file.stat().st_mtime, 1))
    return facts


def start(what, command, env=None, job=None):
    if running["process"] is not None and running["process"].poll() is None:
        raise RuntimeError(f"the lab is already running: {running['what']}")
    if others_running():
        raise RuntimeError("a DELTA run is already going on this computer -- wait for it to end")

    running.update(what=what, job=job, since=time.time(),
                   process=subprocess.Popen([str(c) for c in command], cwd=str(SIM), env={**os.environ, **(env or {})},
                                            stdout=open(DATA / "jobs" / "last.log", "w"), stderr=subprocess.STDOUT,
                                            start_new_session=True))


def quick(command):
    got = subprocess.run([str(c) for c in command], cwd=str(SIM), capture_output=True, text=True)

    if got.returncode != 0:
        raise RuntimeError((got.stderr or got.stdout).strip().splitlines()[-1] if (got.stderr or got.stdout) else "failed")

    return json.loads(got.stdout.strip().splitlines()[-1])


# What the app may only do signed in; and, for a scan, with its drone connected.
SIGNED_IN = {"/api/newenv", "/api/envedit", "/api/delete", "/api/deletehouse", "/api/finish"}


def guard(path, ask, user):
    from_app = path in SIGNED_IN or (path == "/api/remap" and ask.get("scope") == "area")
    if not from_app:
        return
    if user is None:
        raise PermissionError("sign in first")
    if path in ("/api/newenv", "/api/remap"):
        drone = account._drone()
        if drone["owner"] != user["id"] or not drone["connected"]:
            raise PermissionError("connect your drone first (My drone)")


def drone_status(user):
    live = None
    folder = live_map_dir()
    if folder is not None and (folder / "live.json").exists():
        try:
            live = json.loads((folder / "live.json").read_text())
        except Exception:  # being replaced
            pass
    return account.status(user, state()["running"], DATA / "jobs", live)


def act(path, ask):
    if path in NEEDS_HABITAT and not HAS_HABITAT:
        raise RuntimeError("this needs the Habitat simulator set up on this computer (simulation/README.md). "
                           "Without it you can look at the maps, compare scans, rename and delete")
    if path in ("/api/newenv", "/api/remap"):
        can_scan(ask)

    if path == "/api/save":
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(ask["edit"], handle)
        return quick([PY, TOOLS / "lab_jobs.py", "save", "--house", ask["house"], "--edit", handle.name])

    if path == "/api/compare":
        python = science_py()
        if python is None:
            raise RuntimeError("comparing needs numpy and OpenCV for Python: "
                               "pip install numpy opencv-python-headless, then start DELTA again")
        return quick([python, TOOLS / "lab_jobs.py", "compare", "--house", ask["house"], "--a", ask["a"], "--b", ask["b"],
                      "--least", str(float(ask.get("least", 0.3)))])

    if path == "/api/finish":
        how = ask.get("how")
        return finish(how if how in ("cancel", "pause", "resume") else "finish")

    if path in ("/api/delete", "/api/deletehouse"):
        # Not while the drone is out over that environment.
        job = json.loads(job_file().read_text()) if job_file() and job_file().exists() else {}
        if running["process"] is not None and running["process"].poll() is None and job.get("house") == ask["house"]:
            raise RuntimeError("the drone is scanning this environment: wait until it is done")
        if path == "/api/delete":
            return quick([PY, TOOLS / "lab_jobs.py", "delete", "--house", ask["house"], "--a", ask["map"]])
        return quick([PY, TOOLS / "lab_jobs.py", "deletehouse", "--house", ask["house"]])

    if path == "/api/envedit":
        return quick([PY, TOOLS / "lab_jobs.py", "edithouse", "--house", ask["house"], "--name", ask.get("name", ""),
                      "--about", ask.get("about", "")])

    if path == "/api/newenv":
        # A new environment: the drone put down in a place it has never been.
        houses = json.loads((DATA / "houses.json").read_text())["houses"]
        looking = ",".join(ask.get("looking", []))
        empty = next((h for h in houses if h["scene"] == ask["scene"] and not h["maps"]), None)
        if empty is not None:
            # Already in the Simulator, never scanned: it becomes this environment.
            hid = empty["id"]
            quick([PY, TOOLS / "lab_jobs.py", "edithouse", "--house", hid, "--name", ask["name"],
                   "--about", ask.get("about", "")])
            command = [PY, TOOLS / "lab_jobs.py", "remap", "--house", hid, "--version", empty.get("current", ""),
                       "--scope", "house", "--name", "First scan", "--looking", looking]
        else:
            if any(h["scene"] == ask["scene"] for h in houses):
                raise RuntimeError("that place already has an environment: rescan it instead")
            number = max([int(h["id"][1:]) for h in houses if h["id"][1:].isdigit()] + [1]) + 1
            hid = f"h{number}"
            command = [PY, TOOLS / "lab_jobs.py", "newenv", "--house", hid, "--scene", ask["scene"],
                       "--name", ask["name"], "--about", ask.get("about", ""), "--looking", looking]
        job = f"{hid}_{time.strftime('%Y%m%d-%H%M%S')}"
        start(f"remapping {hid}: a new environment", command + ["--job", job], job=job)
        return {"job": job, "house": hid}

    if path == "/api/current":
        return quick([PY, TOOLS / "lab_jobs.py", "current", "--house", ask["house"], "--version", ask.get("version", "")])

    if path == "/api/hide":
        return quick([PY, TOOLS / "lab_jobs.py", "hide", "--house", ask["house"], "--a", ask["map"]])

    if path == "/api/dock":
        if running["process"] is not None and running["process"].poll() is None:
            raise RuntimeError("the drone is out: place the dock when it is back")
        house = next(h for h in json.loads((DATA / "houses.json").read_text())["houses"] if h["id"] == ask["house"])
        return place_dock(house["scene"], ask["xy"], ask.get("heading", 0.0))

    if path == "/api/addhouse":
        houses = json.loads((DATA / "houses.json").read_text())["houses"]
        number = max([int(h["id"][1:]) for h in houses if h["id"][1:].isdigit()] + [1]) + 1
        hid = f"h{number}"
        job = f"add_{hid}_{time.strftime('%Y%m%d-%H%M%S')}"
        start(f"adding a house: {ask['scene']}", [PY, TOOLS / "lab_jobs.py", "addhouse", "--house", hid,
                                                  "--scene", ask["scene"], "--name", ask.get("name") or f"House {number}",
                                                  "--job", job], job=job)
        return {"job": job, "house": hid}

    if path == "/api/rename":
        return quick([PY, TOOLS / "lab_jobs.py", "rename", "--house", ask["house"], "--a", ask["map"],
                      "--name", ask["name"]])

    if path == "/api/remap":
        job = f"{ask['house']}_{time.strftime('%Y%m%d-%H%M%S')}"
        version = ask.get("version")
        if version is None:
            # DELTA Home does not ask: the house as the Simulator window has
            # it now (its layout in use; before that existed, the newest saved).
            house = next(h for h in json.loads((DATA / "houses.json").read_text())["houses"] if h["id"] == ask["house"])
            version = house["current"] if "current" in house else (house["versions"][-1]["id"] if house.get("versions") else "")
        command = [PY, TOOLS / "lab_jobs.py", "remap", "--house", ask["house"], "--version", version,
                   "--scope", ask["scope"], "--job", job, "--name", ask.get("name", ""),
                   "--looking", ",".join(ask.get("looking", []))]
        if ask["scope"] == "room":
            command += ["--base", ask["base"], "--room", ask["room"]]
        if ask["scope"] == "area":
            # Rooms, a drawn region, the space round an object, an earlier
            # area: tools/lab_jobs.py area_loops() reads it.
            area = DATA / "jobs" / f"{job}_area.json"
            area.write_text(json.dumps(ask["area"]))
            command += ["--base", ask["base"], "--area", area]
        what = f"remapping {ask['house']}: " + {"house": "the whole house", "room": ask.get("room"),
                                                "area": "an area"}[ask["scope"]]
        start(what, command, job=job)
        return {"job": job}

    if path == "/api/open":
        house = next(h for h in json.loads((DATA / "houses.json").read_text())["houses"] if h["id"] == ask["house"])
        env = {"HSSD_SCENE": house["scene"], "HSSD_VERSION": ask.get("version", ""),
               "DELTA_LAB_LIVE": str(DATA / "lab" / "live.json"), **conda_env()}
        # The simulator window itself (--no-brain: fly the drone round from
        # its dock, nothing mapped, the drone's maps and memory untouched),
        # its furniture following the editor live (delta/furniture.py).
        command = ["bash", SIM / "run_drone.sh", "--no-brain"]
        if viewer["process"] is not None and viewer["process"].poll() is None:
            raise RuntimeError("the 3D view is already open")
        if landed():
            # A scan is making its map: the drone has landed and the
            # simulator is free, so the 3D view opens beside it, in its own
            # slot (never the scan's: closing it cannot touch the scan).
            viewer.update(house=house["id"], process=subprocess.Popen(
                [str(c) for c in command], cwd=str(SIM), env={**os.environ, **env},
                stdout=open(DATA / "jobs" / "viewer.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
            return {"opened": True, "beside": running["job"]}
        start(f"simulator window: {house['name']} ({ask.get('version') or 'original'})", command, env=env)
        return {"opened": True}

    if path == "/api/live":
        # What the editor holds right now, for the live window to show.
        # Written whole and swapped in, so the window never reads half a file.
        live = DATA / "lab" / "live.json"
        part = live.with_suffix(".part")
        part.write_text(json.dumps(ask))
        os.replace(part, live)
        return {"ok": True}

    if path == "/api/stop":
        process = running["process"]
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        return {"stopped": True}

    raise KeyError(path)


class Lab(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, *args):
        pass

    def end_headers(self):
        # The data files change as maps are made; never serve a stale one.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def answer(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def user(self):
        return account.user_of(account.ticket_in(self.headers.get("Cookie")))

    def go(self, where):
        self.send_response(302)
        self.send_header("Location", where)
        self.end_headers()

    def do_GET(self):
        page = self.path.split("?")[0]
        if page == "/":
            # The app is the front door; the classic viewer stays at /index.html.
            return self.go("/home.html")
        if page == "/home.html" and self.user() is None:
            return self.go("/login.html")
        if page == "/login.html" and self.user() is not None:
            return self.go("/home.html")
        if page == "/api/me":
            user = self.user()
            return self.answer(200, user) if user else self.answer(401, {"error": "not signed in",
                                                                         "accounts": account.count()})
        if page.startswith("/api/drone"):
            user = self.user()
            if user is None:
                return self.answer(401, {"error": "not signed in"})
            if page == "/api/drone/nearby":
                return self.answer(200, account.nearby())
            return self.answer(200, drone_status(user))
        if self.path.startswith("/api/state"):
            return self.answer(200, state())
        if self.path.startswith("/api/catalogue"):
            return self.answer(200, catalogue())
        if self.path.startswith("/api/livemap.png"):
            folder = live_map_dir()
            got = (folder / "map.png").read_bytes() if folder and (folder / "map.png").exists() else None
            if got is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(got)))
            self.end_headers()
            self.wfile.write(got)
            return
        if self.path.startswith("/api/live.jpg"):
            folder = live_map_dir()
            try:
                got = (folder / "cam.jpg").read_bytes() if folder else None
            except OSError:  # being swapped: the page asks again
                got = None
            if not got:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(got)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(got)
            return
        if self.path.startswith("/api/live.png"):
            got = live_frame("left_png")
            if got is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(got)))
            self.end_headers()
            self.wfile.write(got)
            return
        if self.path.startswith("/api/live"):
            return self.answer(200, live_facts())
        return super().do_GET()

    def signed(self, body, cookie):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def accounts(self, path, ask):
        """Signing up, in and out, and the drone. False: not one of these."""
        if path == "/api/register":
            account.register(ask.get("name"), ask.get("email"), ask.get("password"))
            path = "/api/login"
        if path == "/api/login":
            ticket, user, last = account.login(ask.get("email"), ask.get("password"), bool(ask.get("keep")))
            cookie = f"{account.COOKIE}={ticket}; Path=/; HttpOnly; SameSite=Strict"
            self.signed(user, cookie + (f"; Max-Age={last}" if ask.get("keep") else ""))
            return True
        if path == "/api/logout":
            account.logout(account.ticket_in(self.headers.get("Cookie")))
            self.signed({"signed_out": True}, f"{account.COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0")
            return True
        if not path.startswith("/api/drone/"):
            return False
        user = self.user()
        if user is None:
            raise PermissionError("sign in first")
        how = path.rsplit("/", 1)[-1]
        if how == "connect":
            got = account.connect(user, ask.get("ssid"), ask.get("name"))
        elif how in ("disconnect", "forget"):
            got = account.disconnect(user, forget=how == "forget")
        elif how == "reconnect":
            got = account.reconnect(user)
        elif how == "rename":
            got = account.rename(user, ask.get("name"))
        else:
            raise KeyError(path)
        self.answer(200, got)
        return True

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            ask = json.loads(self.rfile.read(length) or b"{}")
            if self.accounts(self.path, ask):
                return
            guard(self.path, ask, self.user())
            self.answer(200, act(self.path, ask))
        except KeyError:
            self.answer(404, {"error": "no such action"})
        except PermissionError as error:
            self.answer(401 if "sign in" in str(error) or "password" in str(error) else 403, {"error": str(error)})
        except (ValueError, LookupError) as error:
            self.answer(400, {"error": str(error)})
        except Exception as error:  # shown on the page
            self.answer(409, {"error": str(error)})


class Threaded(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(args):
    (DATA / "jobs").mkdir(parents=True, exist_ok=True)
    seed()
    sample_docks()
    hssd_extras()
    adopt()

    with Threaded(("", args.port), Lab) as server:
        print(f"viewer on http://localhost:{args.port}  (ctrl-c to stop)", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8777)

    main(parser.parse_args())
