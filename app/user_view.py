"""User View: what the product would show a drone owner, as a proof of concept.

Module      : user_view.py   (Design: User View)
Date        : Created 2026-12-03
Programmer  : Sebastian

DESCRIPTION
    The admin dashboard is for the team; this is the customer-facing side.
    It pairs and connects to a drone by its SSID, then reports the drone's
    battery, whether it is charging, whether it is active (flying), the
    strength of the connection, and which room of the house it is in.

    There is no real drone yet, so all of it is simulated and hard coded,
    including pairing. The readings change over time in a way that makes
    sense: the battery drains while one of the account's simulations is
    running ("flying") and charges on the dock otherwise; the signal wavers
    and can drop out for a few seconds in flight; the drone moves between
    neighbouring rooms while it flies and stays put while docked.

    Pairing is pretend: the one accepted SSID is DEMO_SSID. The page tells
    the user it pairs the drone to their account, as the real product would,
    but nothing is read from or written to the database.

IMPORTANT FUNCTIONS
    drone_status(request) -> dict
        GET /api/user/drone.
        In : the session cookie.
        Out: {"connection", "drone", "telemetry", "flight", "plan"}; see
             _status. Telemetry is None unless connected.
    connect(info, request) -> dict
        POST /api/user/connect.
        In : {"ssid"}. Out: the new status, plus "paired": True the
             first time this account connects.
        Errors: 400 empty SSID, 404 not DEMO_SSID.
    reconnect(request) -> dict
        POST /api/user/reconnect: connects again to the last drone.
    disconnect(request) -> dict
        POST /api/user/disconnect: disconnects; the drone is remembered.

IMPORTANT DATA STRUCTURES
    PLAN : list[dict]
        The house as named rectangles in metres (x, y, width, height), a
        simplified HSSD house 102816036. The page draws it as a floor plan.
    NEIGHBOURS : dict[str, list[str]]
        Room -> rooms that share a wall segment with it; worked out from PLAN.
    _drones : dict[int, dict]
        user_id -> that account's simulated drone: drone_id, ssid,
        connection, battery, charging, signal, room, position, timestamps.
        In memory, so a server restart starts everyone disconnected.

ALGORITHMS
    Time-stepped simulation on demand: nothing runs in the background. Each
    request advances the account's drone by the real time since the last
    one (battery drain or charge, signal random walk, room moves). Chosen
    over a background timer thread because it costs nothing while nobody is
    looking, and a page that comes back after ten minutes still sees ten
    minutes' worth of change.

    Signal: a bounded random walk around a target (high on the dock, lower
    and noisier in flight). Below WEAK it reads as a weak connection; below
    LOST in flight the link drops for 6-12 seconds, then reconnects itself.

    Movement: in flight, the drone moves to a random neighbouring room
    every 15-40 seconds, so it travels through the hallway the way a real
    drone would instead of jumping across the house.
"""

import random
import threading
import time

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

import simulations

router = APIRouter()

# Set by main.py, the same way simulations.py gets its hooks: the user_id
# behind a request's login ticket (None if not logged in).
user_for_request = None

# The one SSID that connects. Hard coded: in the real product it would be
# printed on the drone's label and checked against the database.
DEMO_SSID = "DELTA-4F2A"
DEMO_DRONE_ID = 1

# ---------------------------------------------------------------------------
# The house
# ---------------------------------------------------------------------------

# A simplified plan of HSSD house 102816036 (about 29 x 21 m), in metres.
# Every room touches the hallway, so a flight between rooms passes through it.
PLAN = [
    {"name": "Garage",           "x": 0,  "y": 0,  "w": 7,  "h": 8},
    {"name": "Kitchen",          "x": 7,  "y": 0,  "w": 7,  "h": 8},
    {"name": "Dining room",      "x": 14, "y": 0,  "w": 6,  "h": 8},
    {"name": "Family room",      "x": 20, "y": 0,  "w": 5,  "h": 8},
    {"name": "Guest bathroom",   "x": 25, "y": 0,  "w": 4,  "h": 8},
    {"name": "Hallway",          "x": 0,  "y": 8,  "w": 29, "h": 3},
    {"name": "Office",           "x": 0,  "y": 11, "w": 6,  "h": 10},
    {"name": "Primary bedroom",  "x": 6,  "y": 11, "w": 8,  "h": 10},
    {"name": "Bathroom",         "x": 14, "y": 11, "w": 4,  "h": 10},
    {"name": "Bedroom 2",        "x": 18, "y": 11, "w": 6,  "h": 10},
    {"name": "Bedroom 3",        "x": 24, "y": 11, "w": 5,  "h": 10},
]
ROOMS = {room["name"]: room for room in PLAN}


def _touch(a, b):
    """True if rooms a and b share a stretch of wall (not just a corner)."""
    overlap_x = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    overlap_y = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    side_by_side = (a["x"] + a["w"] == b["x"] or b["x"] + b["w"] == a["x"]) and overlap_y > 0
    stacked = (a["y"] + a["h"] == b["y"] or b["y"] + b["h"] == a["y"]) and overlap_x > 0
    return side_by_side or stacked


NEIGHBOURS = {a["name"]: [b["name"] for b in PLAN if b is not a and _touch(a, b)] for a in PLAN}

# ---------------------------------------------------------------------------
# How the readings behave
# ---------------------------------------------------------------------------

DRAIN_PER_SECOND = 1 / 15      # in flight: 1% every 15 s, about 25 minutes from full
CHARGE_PER_SECOND = 1 / 4      # on the dock: 1% every 4 s, about 7 minutes from empty
LOW_BATTERY = 20               # below this the page warns
WEAK = 40                      # signal below this reads as a weak connection
LOST = 12                      # in flight, below this the link drops for a moment
ROOM_SECONDS = (15, 40)        # in flight, how long it stays in a room
OUTAGE_SECONDS = (6, 12)       # how long a dropped link takes to come back

_lock = threading.Lock()
_drones = {}
_paired = set()      # accounts that have connected once, so they show as paired
_random = random.Random()


def _spot_in(room_name):
    """A random point inside a room, kept 0.5 m off the walls, in metres."""
    room = ROOMS[room_name]
    return (round(_random.uniform(room["x"] + 0.5, room["x"] + room["w"] - 0.5), 1),
            round(_random.uniform(room["y"] + 0.5, room["y"] + room["h"] - 0.5), 1))


def _new_drone(drone_id, ssid, now):
    """A drone as it is when first connected: on its dock in a random room."""
    room = _random.choice([room["name"] for room in PLAN if room["name"] != "Hallway"])
    return {
        "drone_id": drone_id,
        "ssid": ssid,
        "connection": "connected",      # connected / lost / disconnected
        "battery": _random.uniform(55, 95),
        "charging": False,
        "signal": _random.uniform(75, 95),
        "room": room,
        "dock": room,                   # where it lands and charges
        "position": _spot_in(room),
        "altitude": 0.0,
        "next_move": now + _random.uniform(*ROOM_SECONDS),
        "back_at": 0.0,                 # when a dropped link comes back
        "updated": now,
        "connected_at": now,
    }


def _advance(drone, flying, now):
    """Moves the simulated drone forward to `now`. Call with _lock held."""
    seconds = max(0.0, now - drone["updated"])
    drone["updated"] = now

    # Battery: drains in flight, charges on the dock until full
    if flying:
        drone["charging"] = False
        drone["battery"] = max(0.0, drone["battery"] - seconds * DRAIN_PER_SECOND)
    else:
        drone["battery"] = min(100.0, drone["battery"] + seconds * CHARGE_PER_SECOND)
        drone["charging"] = drone["battery"] < 100.0

    # Signal: a random walk toward a target. Steady on the dock; lower and
    # noisier in flight, with the odd deep dip as it goes behind walls.
    target, wobble = (62, 14) if flying else (88, 3)
    if flying and _random.random() < 0.06:
        target = 8
    steps = max(1, min(int(seconds / 2), 30))
    for _ in range(steps):
        drone["signal"] += (target - drone["signal"]) * 0.35 + _random.gauss(0, wobble)
        drone["signal"] = min(100.0, max(0.0, drone["signal"]))

    # A dropped link comes back by itself; a very weak one in flight drops
    if drone["connection"] == "lost" and now >= drone["back_at"]:
        drone["connection"] = "connected"
        drone["signal"] = max(drone["signal"], WEAK + 5)
    elif drone["connection"] == "connected" and flying and drone["signal"] < LOST:
        drone["connection"] = "lost"
        drone["back_at"] = now + _random.uniform(*OUTAGE_SECONDS)

    # Where it is: moves room to room in flight, flies home to its dock after
    if flying:
        # Takes off to about 1 m, then holds between 0.8 and 1.8 m
        drone["altitude"] = round(min(1.8, max(0.8, drone["altitude"] + _random.gauss(0, 0.1))), 2)
        if now >= drone["next_move"]:
            drone["room"] = _random.choice(NEIGHBOURS[drone["room"]])
            drone["next_move"] = now + _random.uniform(*ROOM_SECONDS)
            drone["position"] = _spot_in(drone["room"])
        else:
            x, y = drone["position"]
            room = ROOMS[drone["room"]]
            drone["position"] = (
                round(min(room["x"] + room["w"] - 0.5, max(room["x"] + 0.5, x + _random.gauss(0, 0.3))), 1),
                round(min(room["y"] + room["h"] - 0.5, max(room["y"] + 0.5, y + _random.gauss(0, 0.3))), 1),
            )
    elif drone["altitude"] > 0 or drone["room"] != drone["dock"]:
        drone["altitude"] = 0.0
        drone["room"] = drone["dock"]
        drone["position"] = _spot_in(drone["dock"])


def _minutes(value):
    """Rounds a duration in seconds to whole minutes, at least 1."""
    return max(1, round(value / 60))


def _status(user_id, now=None):
    """Everything the page shows, for one account. Call with _lock held.

    Returns:
        dict: connection ("none", "connected", "lost" or "disconnected"),
        drone {"ssid"} or None, telemetry (None unless connected or lost),
        flight {"active", "title"}, and the floor plan.
    """
    now = time.time() if now is None else now
    flight_title = simulations.running_for_user(user_id)
    flying = flight_title is not None
    drone = _drones.get(user_id)

    if drone is None:
        return {"connection": "none", "drone": None, "telemetry": None,
                "flight": {"active": flying, "title": flight_title}, "plan": PLAN}

    _advance(drone, flying, now)

    telemetry = None
    if drone["connection"] in ("connected", "lost"):
        battery = round(drone["battery"])
        if drone["charging"]:
            estimate = "Full in about %d min" % _minutes((100 - drone["battery"]) / CHARGE_PER_SECOND)
        elif flying:
            estimate = "About %d min of flight left" % _minutes(drone["battery"] / DRAIN_PER_SECOND)
        else:
            estimate = "Fully charged"
        signal = round(drone["signal"])
        telemetry = {
            "battery": battery,
            "charging": drone["charging"],
            "battery_estimate": estimate,
            "battery_low": battery < LOW_BATTERY,
            "active": flying,
            "signal": signal,
            "signal_bars": 0 if drone["connection"] == "lost" else min(4, 1 + signal // 25),
            "weak": drone["connection"] == "connected" and signal < WEAK,
            "room": drone["room"],
            "dock": drone["dock"],
            "position": {"x": drone["position"][0], "y": drone["position"][1], "z": drone["altitude"]},
            "connected_for": _minutes(now - drone["connected_at"]),
        }

    return {
        "connection": drone["connection"],
        "drone": {"ssid": drone["ssid"]},
        "telemetry": telemetry,
        "flight": {"active": flying, "title": flight_title},
        "plan": PLAN,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def _user(request: Request):
    """The logged-in user's id. Raises HTTPException(401) if there is none."""
    user_id = user_for_request(request) if user_for_request else None
    if user_id is None:
        raise HTTPException(status_code=401, detail="Log in first")
    return user_id


class ConnectInfo(BaseModel):
    """Body of POST /api/user/connect: the SSID on the drone's label."""
    ssid: str = ""


def _link(user_id, ssid):
    """Checks the SSID and connects. Pretend pairing: nothing touches the database.

    Returns:
        bool: True the first time this account connects (shown as "paired").

    Raises:
        HTTPException: 400 empty, 404 not DEMO_SSID.
    """
    ssid = ssid.strip()
    if not ssid:
        raise HTTPException(status_code=400, detail="Enter the SSID from your drone's label.")
    if ssid.upper() != DEMO_SSID:
        raise HTTPException(status_code=404,
                            detail="No drone uses that SSID. Check the label under your drone.")

    now = time.time()
    with _lock:
        paired = user_id not in _paired
        _paired.add(user_id)
        current = _drones.get(user_id)
        if current:
            # Same drone again: keep its battery and room, just reconnect
            _advance(current, simulations.running_for_user(user_id) is not None, now)
            current["connection"] = "connected"
            current["connected_at"] = now
            current["signal"] = max(current["signal"], 70.0)
        else:
            _drones[user_id] = _new_drone(DEMO_DRONE_ID, DEMO_SSID, now)
    return paired


@router.get("/api/user/drone")
def drone_status(request: Request):
    """GET /api/user/drone: the account's drone, as the user view shows it.

    Returns:
        dict: see _status.
    """
    user_id = _user(request)
    with _lock:
        return _status(user_id)


@router.post("/api/user/connect")
def connect(info: ConnectInfo, request: Request):
    """POST /api/user/connect: connects to the drone by SSID (pretend pairing the first time).

    Args:
        info (ConnectInfo): the SSID.

    Returns:
        dict: the status (see _status) plus "paired": True the first time
        this account connects.
    """
    user_id = _user(request)
    paired = _link(user_id, info.ssid)
    with _lock:
        return {**_status(user_id), "paired": paired}


@router.post("/api/user/reconnect")
def reconnect(request: Request):
    """POST /api/user/reconnect: connects again to the last drone.

    Raises:
        HTTPException(409): there is no drone to reconnect to.
    """
    user_id = _user(request)
    with _lock:
        drone = _drones.get(user_id)
        ssid = drone["ssid"] if drone else None
    if ssid is None:
        raise HTTPException(status_code=409, detail="There is no drone to reconnect to. Enter its SSID.")
    _link(user_id, ssid)
    with _lock:
        return _status(user_id)


@router.post("/api/user/disconnect")
def disconnect(request: Request):
    """POST /api/user/disconnect: disconnects; the drone is remembered for Reconnect."""
    user_id = _user(request)
    with _lock:
        drone = _drones.get(user_id)
        if drone is not None:
            _advance(drone, simulations.running_for_user(user_id) is not None, time.time())
            drone["connection"] = "disconnected"
        return _status(user_id)
