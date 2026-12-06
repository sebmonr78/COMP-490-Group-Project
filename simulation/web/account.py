"""DELTA Home's accounts and the drone paired to them. Standard library only
(serve.py runs on the system python).

Accounts
    web/data/users.json     name, email, password hash (PBKDF2-SHA256, its own
                            random salt), when made. Never the password itself.
    web/data/sessions.json  who is signed in: the SHA-256 of each sign-in
                            ticket (the ticket itself lives only in the
                            browser's cookie), whose it is, when it ends.
    Five wrong passwords for one email: that email is locked for five minutes.

The drone
    There is one drone (the simulator's), so its state is one file:
    web/data/drone.json -- which account it is paired to, whether the app is
    connected to it, its battery and temperatures, its last mission.

    PRETEND: there is no real drone yet. Pairing takes the SSID printed on
    the drone's label (DEMO_SSID); the readings -- battery, temperatures, CPU,
    memory, signal -- are made up, but follow what the simulated drone is
    really doing: they drain, heat and load up while a scan flies and recover
    on the dock. The mission times (running for, time left) are real: from the
    scan job that is running and how long earlier scans took.
"""

import hashlib
import hmac
import json
import math
import os
import random
import re
import secrets
import statistics
import threading
import time
from pathlib import Path

# DELTA_ACCOUNTS: keep these files somewhere else (a throwaway folder to try things in).
DATA = Path(os.environ.get("DELTA_ACCOUNTS") or Path(__file__).resolve().parent / "data")
USERS = DATA / "users.json"
SESSIONS = DATA / "sessions.json"
DRONE = DATA / "drone.json"

COOKIE = "delta_home"
KEEP_DAYS = 30          # "Keep me signed in"
SHORT_HOURS = 12        # otherwise
MAX_TRIES = 5
LOCK_MINUTES = 5
ROUNDS = 200_000

DEMO_SSID = "DELTA-4F2A"            # printed on the (pretend) drone's label
NEARBY = [DEMO_SSID]                # what "Search nearby" finds
HARDWARE = {"model": "DELTA one", "computer": "Raspberry Pi 5 · 8 GB", "firmware": "DELTA OS 0.9.4",
            "memory_gb": 8.0, "storage_gb": 128.0, "battery_wh": 99.0,
            "sensors": ["Stereo cameras (2 × OV9281)", "Colour camera (OV9782)", "Lidar (LD06)",
                        "Distance ring (VL53L8CX)", "Motion sensor (IMU)"]}

# A scan's steps (tools/lab_jobs.py, run_keep.sh) and what the drone is doing in each.
STAGE = {"starting": "prepare", "route": "prepare", "plan": "prepare", "objects_lab": "prepare", "photos": "prepare",
         "fly": "fly", "depth": "build", "export": "build", "set": "build", "train": "build", "web": "build",
         "greydep": "build", "objects": "objects", "splice": "maps", "maps": "maps", "tidy": "maps", "done": "done"}
GUESS_MINUTES = {"house": 30.0, "area": 10.0}   # before there are earlier scans to go by

lock = threading.Lock()
failures = {}            # email -> {"count", "until"}


def _read(path, empty):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return empty


def _write(path, data):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1))
    os.replace(part, path)


# ---------------------------------------------------------------------------
# Accounts


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ROUNDS).hex()


def count():
    return len(_read(USERS, {"users": []})["users"])


def public(user):
    return {"id": user["id"], "name": user["name"], "email": user["email"], "since": user["made"]}


def register(name, email, password):
    name, email = (name or "").strip(), (email or "").strip().lower()
    if not name or not email or not password:
        raise ValueError("fill in your name, email and a password")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("that email does not look right")
    if len(password) < 8:
        raise ValueError("the password needs at least 8 characters")
    with lock:
        users = _read(USERS, {"users": []})
        if any(u["email"] == email for u in users["users"]):
            raise ValueError("there is already an account with that email")
        salt = secrets.token_hex(16)
        user = {"id": f"u{len(users['users']) + 1}", "name": name, "email": email, "salt": salt,
                "hash": _hash(password, salt), "made": time.time()}
        users["users"].append(user)
        _write(USERS, users)
    return public(user)


def login(email, password, keep=False):
    """A ticket for the cookie, the user, and how long the ticket lasts (s)."""
    email = (email or "").strip().lower()
    with lock:
        wrong = failures.get(email)
        if wrong and wrong["until"] > time.time():
            minutes = math.ceil((wrong["until"] - time.time()) / 60)
            raise PermissionError(f"too many wrong passwords: try again in {minutes} min")
        user = next((u for u in _read(USERS, {"users": []})["users"] if u["email"] == email), None)
        if user is None or not hmac.compare_digest(_hash(password or "", user["salt"]), user["hash"]):
            wrong = failures.setdefault(email, {"count": 0, "until": 0})
            wrong["count"] += 1
            if wrong["count"] >= MAX_TRIES:
                wrong.update(count=0, until=time.time() + LOCK_MINUTES * 60)
            raise PermissionError("wrong email or password")
        failures.pop(email, None)

        ticket = secrets.token_urlsafe(32)
        last = KEEP_DAYS * 86400 if keep else SHORT_HOURS * 3600
        sessions = {k: v for k, v in _read(SESSIONS, {}).items() if v["until"] > time.time()}
        sessions[hashlib.sha256(ticket.encode()).hexdigest()] = {"user": user["id"], "until": time.time() + last}
        _write(SESSIONS, sessions)
    return ticket, public(user), last


def user_of(ticket):
    if not ticket:
        return None
    session = _read(SESSIONS, {}).get(hashlib.sha256(ticket.encode()).hexdigest())
    if not session or session["until"] < time.time():
        return None
    user = next((u for u in _read(USERS, {"users": []})["users"] if u["id"] == session["user"]), None)
    return public(user) if user else None


def logout(ticket):
    if not ticket:
        return
    with lock:
        sessions = _read(SESSIONS, {})
        sessions.pop(hashlib.sha256(ticket.encode()).hexdigest(), None)
        _write(SESSIONS, sessions)


def ticket_in(cookie_header):
    for part in (cookie_header or "").split(";"):
        key, _, value = part.strip().partition("=")
        if key == COOKIE:
            return value
    return None


# ---------------------------------------------------------------------------
# The drone: pairing and connecting


def _drone():
    return _read(DRONE, {"owner": None, "ssid": None, "name": None, "connected": False, "since": None,
                         "battery": 100.0, "cpu_temp": 46.0, "battery_temp": 27.0, "t": time.time(),
                         "flights": 0, "flown_s": 0.0, "mission": None, "last": None})


def nearby():
    """A pretend Wi-Fi search: the drones in range, and how strong."""
    time.sleep(1.2)                      # searching takes a moment, as it would
    return {"found": [{"ssid": s, "signal": random.randint(72, 92)} for s in NEARBY]}


def connect(user, ssid, name=None):
    ssid = (ssid or "").strip().upper()
    if not ssid:
        raise ValueError("type the SSID from the label under your drone")
    time.sleep(1.5)                      # pairing takes a moment, as it would
    if ssid not in NEARBY:
        raise LookupError(f"no drone called {ssid} is in range: check the label, and that the drone is switched on")
    with lock:
        drone = _drone()
        # The drone is pretend and the accounts all live on this one computer
        # (a second account, a forgotten password): pairing it here moves it
        # to this account, rather than locking this one out of scanning.
        moved = bool(drone["owner"]) and drone["owner"] != user["id"]
        first = drone["owner"] is None or moved
        drone.update(owner=user["id"], ssid=ssid, connected=True, since=time.time(),
                     name=(name or "").strip() or drone.get("name") or "My drone")
        if first:
            drone["paired"] = time.time()
        _write(DRONE, drone)
    return {"paired": first, "ssid": ssid}


def disconnect(user, forget=False):
    with lock:
        drone = _drone()
        if drone["owner"] != user["id"]:
            raise PermissionError("this is not your drone")
        drone.update(connected=False, since=None)
        if forget:
            drone.update(owner=None, ssid=None, name=None, paired=None)
        _write(DRONE, drone)
    return {"connected": False, "forgotten": forget}


def reconnect(user):
    with lock:
        drone = _drone()
        if drone["owner"] != user["id"]:
            raise PermissionError("this is not your drone")
        drone.update(connected=True, since=time.time())
        _write(DRONE, drone)
    return {"connected": True}


def rename(user, name):
    with lock:
        drone = _drone()
        if drone["owner"] != user["id"]:
            raise PermissionError("this is not your drone")
        drone["name"] = (name or "").strip()[:40] or "My drone"
        _write(DRONE, drone)
    return {"name": drone["name"]}


# ---------------------------------------------------------------------------
# The drone: its readings, and the mission it is on


def _past_minutes(jobs_dir, scope):
    """How long earlier scans of this kind took, start to map ready (minutes)."""
    took = []
    for path in jobs_dir.glob("*.json"):
        job = _read(path, {})
        if job.get("state") != "done" or not job.get("started") or not job.get("updated"):
            continue
        kind = job.get("kind", "")
        if ("house" in kind or "environment" in kind) != (scope == "house"):
            continue
        took.append((job["updated"] - job["started"]) / 60)
    return statistics.median(took) if took else GUESS_MINUTES[scope]


def _mission(running, jobs_dir, live):
    """The scan under way: what, which step, running for, about how long left."""
    job = running.get("job")
    if not running.get("alive") or not job or not str(running.get("what", "")).startswith("remapping"):
        return None
    stage = "done" if job.get("state") == "done" else STAGE.get(job.get("step"), "prepare")
    scope = "house" if "whole" in running["what"] or "new environment" in running["what"] else "area"
    began = job.get("started") or running.get("since") or time.time()
    gone = time.time() - began
    expect = _past_minutes(jobs_dir, scope) * 60
    return {"name": job.get("room") or ("Whole home" if scope == "house" else "Scan"), "house": job.get("house"),
            "stage": stage, "started": began, "running_s": round(gone),
            "left_s": max(round(expect - gone), 60) if stage != "done" else 0,
            "overdue": gone > expect, "paused": bool((live or {}).get("paused"))}


def status(user, running, jobs_dir, live=None):
    """What the My drone page shows. The readings are pretend (see the top)."""
    with lock:
        drone = _drone()
        if drone["owner"] != user["id"]:
            return {"paired": False, "nearby_hint": DEMO_SSID}

        now = time.time()
        step = min(now - drone.get("t", now), 600.0)     # seconds since the last reading
        mission = _mission(running, jobs_dir, live)
        flying = bool(mission and mission["stage"] == "fly" and not mission["paused"])
        hovering = bool(mission and mission["stage"] == "fly" and mission["paused"])
        out = flying or hovering
        charging = not out and drone["battery"] < 99.95

        # Battery: about 25 min of scanning on a full charge (rolling as much
        # as it can, flying the rest); a full charge on the dock in about 50.
        if out:
            drone["battery"] -= step * (100 / (25 * 60)) * (1.25 if hovering else 1.0)
        elif charging:
            drone["battery"] += step * (100 / (50 * 60)) * (0.5 if drone["battery"] > 80 else 1.0)
        drone["battery"] = min(100.0, max(3.0, drone["battery"]))

        # Temperatures ease towards where they settle: the Pi's CPU works hard
        # in flight (cameras, lidar, the map), the battery warms as it drains.
        settle = {"cpu_temp": 68.0 if out else 47.0,
                  "battery_temp": 36.0 if out else (31.0 if charging else 26.0)}
        for key, goal in settle.items():
            drone[key] += (goal - drone[key]) * (1 - math.exp(-step / 120))

        # The last mission: remembered when it ends, flight time counted.
        if out:
            drone["flown_s"] = drone.get("flown_s", 0.0) + step
        if mission and not drone.get("mission"):
            drone["mission"] = {"name": mission["name"], "house": mission["house"], "started": mission["started"]}
        if not mission and drone.get("mission"):
            job = running.get("job") or {}
            ok = job.get("state") == "done"
            drone["last"] = {**drone["mission"], "ended": now, "result": "done" if ok else job.get("state") or "stopped"}
            drone["mission"] = None
            drone["flights"] = drone.get("flights", 0) + 1
        drone["t"] = now
        _write(DRONE, drone)

    jitter = random.uniform
    connected = drone["connected"]
    signal = round(jitter(58, 74) if out else jitter(82, 95)) if connected else 0
    cpu = round(jitter(58, 81) if out else jitter(4, 11)) if connected else None
    memory = round(jitter(3.2, 3.9) if out else jitter(1.1, 1.4), 1) if connected else None
    minutes_left = drone["battery"] / 100 * 25
    return {"paired": True, "connected": connected, "ssid": drone["ssid"], "name": drone["name"],
            "paired_at": drone.get("paired"), "connected_since": drone["since"],
            "where": "out scanning" if out else "on its dock",
            "doing": ("paused, holding where it is" if hovering else "scanning" if flying
                      else "building the map" if mission else "charging" if charging else "resting, fully charged"),
            "battery": round(drone["battery"]), "charging": charging,
            "battery_minutes": round(minutes_left),
            "full_in_min": round((100 - drone["battery"]) / (100 / 50)) if charging else 0,
            "cpu": cpu, "cpu_temp": round(drone["cpu_temp"] + jitter(-0.6, 0.6), 1) if connected else None,
            "battery_temp": round(drone["battery_temp"], 1) if connected else None,
            "memory_used_gb": memory, "signal": signal,
            "storage_used_gb": round(21.4 + drone.get("flights", 0) * 0.6, 1),
            "flights": drone.get("flights", 0), "flown_min": round(drone.get("flown_s", 0) / 60),
            "mission": mission, "last": drone.get("last"), "hardware": HARDWARE, "pretend": True}
