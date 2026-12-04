import re
import secrets
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

# lets the app import db.py from the database folder next to it
sys.path.append(str(Path(__file__).resolve().parents[1] / "database"))

import db
import import_run
import mailer
import passwords
import server_environment

server_environment.configure()

import simulations
import user_view

@asynccontextmanager
async def lifespan(app):
    yield
    # uvicorn is shutting down (Ctrl+C, --reload, terminal closed): stop any
    # simulation it started, and its in-browser screen
    simulations.stop_on_shutdown()

app = FastAPI(lifespan=lifespan)

# folder that holds our web page (index.html)
STATIC = Path(__file__).resolve().parent / "static"


def query(sql, params=()):
    # Opens the database, runs one query, and hands back the rows as plain dicts
    conn = db.connect()
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()

# who is logged in: maps a random session token to (user_id, expires_at)
# it lives in memory, so restarting the server logs everyone out
SESSIONS = {}
SESSION_COOKIE = "delta_session"
SESSION_HOURS = 2  # how long a login lasts before you have to log in again

# wrong passwords per computer + email: (address, email) --> {"count", "locked_until", "last_try"}
# keyed by both, so a stranger on another computer can't lock someone out of their account
# in memory too, so a server restart clears it
FAILED_LOGINS = {}
# wrong passwords per computer over all emails: address --> same kind of entry
FAILED_BY_IP = {}
MAX_LOGIN_FAILURES = 5       # wrong tries (one computer, one email) before the lock
MAX_IP_FAILURES = 20         # wrong tries from one computer, any emails, before the lock
LOGIN_LOCK_MINUTES = 5       # how long a lock lasts
FAILURE_MEMORY_MINUTES = 15  # a computer that stays quiet this long is forgotten

# reset tokens waiting to be used: token --> (user_id, expires_at)
# in memory, like SESSIONS, so a server restart forgets them
RESET_TOKENS = {}
RESET_MINUTES = 15

def current_user(request: Request):
    # the logged in user's id, or None if there is no valid ticket
    token = request.cookies.get(SESSION_COOKIE)
    entry = SESSIONS.get(token)
    if entry is None:
        return None
    user_id, expires_at = entry
    if expires_at < time.time():
        del SESSIONS[token]        # ticket ran out, so throw it away
        simulations.stop_for_session(token)   # and their simulation with it
        return None
    return user_id

def require_login(request: Request):
    # used on the data endpoints: no valid ticket --> 401, no data
    # otherwise hands back the logged in user's id
    user_id = current_user(request)
    if user_id is None:
        raise HTTPException(status_code=401, detail="You got to log in!! Your drone is in another castle.")
    return user_id

def client_address(request: Request):
    """The address of the computer making this request ("unknown" if we can't tell)."""
    return request.client.host if request.client else "unknown"

def forget_old_failures():
    """Throws away wrong-try counts for computers that have been quiet for
    FAILURE_MEMORY_MINUTES, so the two tables can't grow forever."""
    cutoff = time.time() - FAILURE_MEMORY_MINUTES * 60
    for table in (FAILED_LOGINS, FAILED_BY_IP):
        for key in [k for k, entry in table.items() if entry["last_try"] < cutoff]:
            del table[key]

def count_failure(table, key, limit):
    """Adds one wrong try for key. At `limit` tries it locks for LOGIN_LOCK_MINUTES."""
    entry = table.setdefault(key, {"count": 0, "locked_until": 0, "last_try": 0})
    entry["count"] += 1
    entry["last_try"] = time.time()
    if entry["count"] >= limit:
        entry["locked_until"] = time.time() + LOGIN_LOCK_MINUTES * 60
        entry["count"] = 0

# The Run buttons for the simulation scripts (see simulations.py)
# Has to come after require_login: the login check protects all four of its endpoints.
# Each login session (its session cookie) gets its own simulation, so two
# people, or one account on two devices, can each run one at the same time.
# simulations.py reads the same cookie to tell the sessions apart.
simulations.SESSION_COOKIE = SESSION_COOKIE
# Two more things simulations.py needs from this file, handed over the same way
# so it never has to import main.py: who is behind a login ticket, and how to
# save a finished DELTA run's map to that person's account (database/import_run.py)
simulations.user_for_session = lambda token: SESSIONS.get(token, (None,))[0]
simulations.save_finished_run = import_run.import_run
simulations.has_object_scan = import_run.has_object_scan
simulations.restore_last_scan = import_run.restore_last_scan
# Freshness checks and saving must select the same map folder.
simulations.find_map_folder = import_run.find_map_folder
app.include_router(simulations.router, dependencies=[Depends(require_login)])

# The user view (user_view.py): what a drone owner would see. It needs to know
# who is logged in, handed over the same way as above.
user_view.user_for_request = current_user
app.include_router(user_view.router, dependencies=[Depends(require_login)])

@app.get("/")
def home():
    # login page start
    return FileResponse(STATIC / "login.html")


@app.get("/dashboard")
def dashboard(request: Request):
    # not logged in --> goes back to the login page
    if current_user(request) is None:
        return RedirectResponse("/")
    # no-store tells the browser not to keep a copy of this page, so the Back
    # button can't show the dashboard again after logging out
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/static/change_map.js")
def change_map_script():
    """The script both views use to draw a scan's changes on its map (static/change_map.js)."""
    return FileResponse(STATIC / "change_map.js", media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})


@app.get("/user")
def user_page(request: Request):
    """GET /user: the user view (static/user.html). Not logged in: back to the login page."""
    if current_user(request) is None:
        return RedirectResponse("/")
    return FileResponse(STATIC / "user.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    return {"message": "DELTA backend is running"}


@app.get("/api/drones")
def list_drones(user_id: int = Depends(require_login)):
    return query(
        "SELECT drone_id, serial_number, owner_id, status FROM Drone "
        "WHERE owner_id = ?",
        (user_id,),
    )


@app.get("/api/me")
def who_am_i(user_id: int = Depends(require_login)):
    """GET /api/me: who is logged in, for the dashboard header.

    Returns:
        dict: {"first_name", "last_name", "email"} of the logged-in user.
        The password hash is never sent.

    Raises:
        HTTPException: 401 if not logged in (from require_login), or if the
        account no longer exists.
    """
    rows = query("SELECT first_name, last_name, email FROM User WHERE user_id = ?", (user_id,))
    if not rows:
        raise HTTPException(status_code=401, detail="You got to log in!! Your drone is in another castle.")
    return rows[0]


@app.get("/api/sessions")
def list_sessions(user_id: int = Depends(require_login)):
    # Newest scan first, only scans made by this user's drones.
    # change_count, map_count and picture_count let the page's scan picker say what is
    # in each scan, and tell it whether there is a map picture to show.
    scans = query(
        "SELECT s.session_id, s.drone_id, s.started_at, s.ended_at, "
        "(SELECT COUNT(*) FROM ChangeRecord c WHERE c.current_session_id = s.session_id) AS change_count, "
        "(SELECT COUNT(*) FROM MapRecord m WHERE m.session_id = s.session_id) AS map_count, "
        "(SELECT COUNT(*) FROM ObjectRecord o WHERE o.session_id = s.session_id) AS object_count, "
        "(SELECT COUNT(*) FROM File f WHERE f.session_id = s.session_id "
        "AND f.file_type = 'map_export' AND f.mime_type = 'image/png') AS picture_count "
        "FROM Session s JOIN Drone d ON d.drone_id = s.drone_id "
        "WHERE d.owner_id = ? ORDER BY s.started_at DESC, s.session_id DESC",
        (user_id,),
    )

    # Scans saved from a DELTA run (they have a grid.npz) are compared with the
    # user's previous one when they are saved (import_run.py). So that the page can
    # say why a scan has no changes: saved_map, compared_with (the earlier scan's
    # id, None for the first), compared_started_at, and compared_ok (the two maps
    # line up, so they could be compared).
    maps = query(
        "SELECT s.session_id, m.resolution, m.origin_x, m.origin_y FROM Session s "
        "JOIN Drone d ON d.drone_id = s.drone_id "
        "JOIN MapRecord m ON m.session_id = s.session_id "
        "JOIN File f ON f.file_id = m.file_id AND f.filename = ? "
        "WHERE d.owner_id = ? ORDER BY s.session_id",
        (import_run.MAP_FILE, user_id),
    )
    frame = {m["session_id"]: (m["resolution"], m["origin_x"], m["origin_y"]) for m in maps}
    earlier = {}
    last = None
    for m in maps:
        earlier[m["session_id"]] = last
        last = m["session_id"]
    started = {s["session_id"]: s["started_at"] for s in scans}
    for scan in scans:
        before = earlier.get(scan["session_id"])
        scan["saved_map"] = scan["session_id"] in frame
        scan["compared_with"] = before
        scan["compared_started_at"] = started.get(before)
        scan["compared_ok"] = (before is not None
                               and import_run.maps_line_up(frame[before], frame[scan["session_id"]]))
    return scans


@app.get("/api/sessions/{session_id}/map")
def scan_map_picture(session_id: int, user_id: int = Depends(require_login)):
    """The picture (PNG) of a saved scan's map, for the dashboard.

    Only scans saved from a DELTA run have one (see import_run.py); the demo
    scans don't.

    Args:
        session_id (int): the scan.
        user_id (int): the logged-in user (from the ticket).

    Returns:
        FileResponse: the .png, never cached.

    Raises:
        HTTPException: 404 if the scan isn't theirs, has no picture, or the
        file is gone from disk. Same answer for all three, so nobody can tell
        which scan numbers exist by guessing.
    """
    rows = query(
        "SELECT f.storage_url FROM File f "
        "JOIN Session s ON s.session_id = f.session_id "
        "JOIN Drone d ON d.drone_id = s.drone_id "
        "WHERE f.session_id = ? AND d.owner_id = ? "
        "AND f.file_type = 'map_export' AND f.mime_type = 'image/png'",
        (session_id, user_id),
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Map picture not found")

    # storage_url is "saved_runs/session-N/map.png", relative to the folder the
    # database file is in. Never serve anything that isn't inside saved_runs.
    saved = import_run.saved_runs_dir()
    path = (saved.parent / rows[0]["storage_url"]).resolve()
    if saved not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Map picture not found")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/{session_id}/changes")
def list_changes(session_id: int, user_id: int = Depends(require_login)):
    # 404 (not "forbidden") if the scan isn't theirs, so nobody can tell
    # which scan numbers exist by guessing
    owned = query(
        "SELECT 1 FROM Session s JOIN Drone d ON d.drone_id = s.drone_id "
        "WHERE s.session_id = ? AND d.owner_id = ?",
        (session_id, user_id),
    )
    if not owned:
        raise HTTPException(status_code=404, detail="Scan not found")

    # LEFT JOIN keeps changes that aren't tied to a specific object
    return query(
        "SELECT c.change_id, c.change_type, c.x, c.y, c.z, c.description, "
        "c.detected_at, o.label "
        "FROM ChangeRecord c "
        "LEFT JOIN ObjectRecord o ON o.object_id = c.object_id "
        "WHERE c.current_session_id = ? "
        "ORDER BY c.change_id",
        (session_id,),
    )


# Read back out of a change's description (import_run.describe_change() and
# describe_object_change() write them): the extra numbers the map needs
_WAS_AT = re.compile(r"was at (-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)")
_ABOUT = re.compile(r"about (\d+(?:\.\d+)?) x (\d+(?:\.\d+)?) m")


@app.get("/api/sessions/{session_id}/change-map")
def change_map(session_id: int, user_id: int = Depends(require_login)):
    """What the dashboard needs to draw a scan's changes over its map picture.

    Every position is on this scan's own map (the one in the picture): where
    a moved object is now and where it was, where something appeared or went,
    and the size of a changed patch of the map itself.

    Args:
        session_id (int): the scan.
        user_id (int): the logged-in user.

    Returns:
        dict: picture (the URL of its map picture, or None), bounds (where the
        picture's edges are on the map, metres: x0, x1, y0, y1; None without
        a picture), and changes -- change_id, change_type, label (None for a
        patch of map), x, y, description, and from_x, from_y for a move,
        width and height for a patch of map.

    Raises:
        HTTPException: 404 if the scan isn't theirs.
    """
    owned = query(
        "SELECT 1 FROM Session s JOIN Drone d ON d.drone_id = s.drone_id "
        "WHERE s.session_id = ? AND d.owner_id = ?",
        (session_id, user_id),
    )
    if not owned:
        raise HTTPException(status_code=404, detail="Scan not found")

    has_picture = query(
        "SELECT 1 FROM File WHERE session_id = ? AND file_type = 'map_export' AND mime_type = 'image/png'",
        (session_id,),
    )
    bounds = None
    if has_picture:
        bounds = import_run.saved_picture_bounds(import_run.saved_runs_dir() / f"session-{session_id}")

    changes = []
    for change in list_changes(session_id, user_id):
        item = {key: change[key] for key in ("change_id", "change_type", "label", "x", "y", "description")}
        text = change["description"] or ""
        was_at = _WAS_AT.search(text)
        if change["change_type"] == "moved" and was_at:
            item["from_x"], item["from_y"] = float(was_at.group(1)), float(was_at.group(2))
        about = _ABOUT.search(text)
        if change["label"] is None and about:
            item["width"], item["height"] = float(about.group(1)), float(about.group(2))
        changes.append(item)

    return {
        "picture": f"/api/sessions/{session_id}/map" if has_picture and bounds else None,
        "bounds": bounds,
        "changes": changes,
    }


@app.get("/api/sessions/{session_id}/objects")
def list_objects(session_id: int, user_id: int = Depends(require_login)):
    """The objects a scan remembered: what each is and where, on the scan's map.

    A DELTA run saves the objects it trusted -- seen several times, from
    places apart (simulation/delta/brain/objects.py) -- as ObjectRecord rows
    (import_run.py). Same 404 as the changes when the scan isn't theirs.

    Returns:
        list[dict]: object_id, label, x, y, z (metres), confidence (0..1), by label.
    """
    owned = query(
        "SELECT 1 FROM Session s JOIN Drone d ON d.drone_id = s.drone_id "
        "WHERE s.session_id = ? AND d.owner_id = ?",
        (session_id, user_id),
    )
    if not owned:
        raise HTTPException(status_code=404, detail="Scan not found")

    return query(
        "SELECT object_id, label, x, y, z, confidence FROM ObjectRecord "
        "WHERE session_id = ? ORDER BY label, object_id",
        (session_id,),
    )


# =============================================================================
# Login, Recovery and Registration
#
# Component   : Login & Registration endpoints   (Design: Log in State Diagram,
#               "Backend DB" boxes)
# Date        : Created 2026-10-19, last updated 2026-10-26
# Programmer  : Sebastian
#
# DESCRIPTION
#   The backend half of the login page (static/login.html). Logs users in,
#   finds a forgotten email from a phone number, starts a password reset,
#   and creates accounts. Any database failure comes back as a 500, which
#   the page shows as the Server Error Box.
#
# IMPORTANT FUNCTIONS
#   login(LoginInfo) -> {"user_id", "first_name"}       POST /api/login
#       Checks email + password; on success sets the session cookie.
#       401 wrong email or password, 429 locked after too many wrong tries.
#   recover_email(PhoneInfo) -> {"email"}               POST /api/recover-email
#       The account email for a phone number; 404 if none.
#   recover_password(PasswordRecoveryInfo) -> {"message"}  POST /api/recover-password
#       Email + phone must match one account; sends a one-time reset link.
#   register(RegistrationInfo) -> {"message"}           POST /api/register (201)
#       Validates every field, rejects taken email/phone, stores the account
#       with a hashed password. 400 missing or invalid, 409 already taken.
#
# IMPORTANT DATA STRUCTURES
#   LoginInfo, PhoneInfo, PasswordRecoveryInfo, RegistrationInfo
#       Pydantic models: the JSON body each endpoint accepts.
#   SESSIONS : dict[token -> (user_id, expires_at)]
#       Logged-in sessions; the token is the browser's session cookie.
#   Error detail {"message": str, "fields": list | dict}
#       Names every bad field at once, so the page can mark each box.
#
# ALGORITHMS
#   Session tokens: 32 random bytes (secrets.token_urlsafe) kept in a
#   server-side dict with an expiry time. Chosen over signed tokens (JWT)
#   because a session can be ended at once (logout, password reset) and there
#   is no signing key to manage; the cost is that a restart logs everyone out.
#
#   Normalisation before lookup: emails trimmed and lower-cased, phone numbers
#   reduced to digits, so "(555) 555-0100" and "555.555.0100" match.
#
#   One message for a wrong email and a wrong password, so the page does not
#   reveal which emails have accounts.
#
#   Passwords are stored only as PBKDF2 hashes (see database/passwords.py).
# =============================================================================

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8


class LoginInfo(BaseModel):
    """Body of POST /api/login: the email and password typed on the login page."""
    email: str = ""
    password: str = ""


class PhoneInfo(BaseModel):
    """Body of POST /api/recover-email: the phone number on the account."""
    phone_number: str = ""


class PasswordRecoveryInfo(BaseModel):
    """Body of POST /api/recover-password: the account's email and phone number."""
    email: str = ""
    phone_number: str = ""


class RegistrationInfo(BaseModel):
    """Body of POST /api/register: every field of the registration form."""
    first_name: str = ""
    last_name: str = ""
    email: str = ""
    email_confirm: str = ""
    password: str = ""
    password_confirm: str = ""
    phone_number: str = ""


def clean_email(email):
    """Trims and lower-cases an email, so lookups ignore case and spaces.

    Args:
        email (str): as typed.

    Returns:
        str: the normalised email.
    """
    return email.strip().lower()


def clean_phone(phone):
    """Keeps only the digits of a phone number.

    Args:
        phone (str): as typed, e.g. "(555) 555-0100".

    Returns:
        str: e.g. "5555550100".
    """
    return re.sub(r"\D", "", phone)


def run(sql, params=()):
    """Runs one query, turning a database failure into a 500 for the Server Error Box.

    Args:
        sql (str): the query, with ? placeholders.
        params (tuple): values for the placeholders.

    Returns:
        list[dict]: the rows.

    Raises:
        HTTPException(500): the database could not be reached.
    """
    try:
        return query(sql, params)
    except sqlite3.Error:
        raise HTTPException(status_code=500, detail="Server error: could not reach the database")


@app.get("/login")
def login_page():
    """GET /login: the login page (static/login.html)."""
    return FileResponse(STATIC / "login.html")

@app.post("/api/login")
def login(info: LoginInfo, request: Request, response: Response):
    """POST /api/login: logs a user in.

    Args:
        info (LoginInfo): email and password.
        response: used to set the session cookie.

    Returns:
        dict: {"user_id", "first_name"}; the browser gets the session cookie,
        valid for SESSION_HOURS.

    Raises:
        HTTPException: 401 wrong email or password (one message for both),
        429 locked after too many wrong tries from this computer, 500 database error.
    """
    email = clean_email(info.email)
    address = client_address(request)
    forget_old_failures()

    # Locked out? Two locks are checked: this computer + this email, and this
    # computer overall. Checked before the password, so even the right password
    # is refused until the lock runs out.
    for entry in (FAILED_LOGINS.get((address, email)), FAILED_BY_IP.get(address)):
        if entry and entry["locked_until"] > time.time():
            minutes = int((entry["locked_until"] - time.time()) // 60) + 1
            raise HTTPException(
                status_code=429,
                detail=f"Too many wrong tries. Try again in {minutes} minute(s).",
            )

    # Backend DB: check if email and password are a correct pair
    rows = run(
        "SELECT user_id, first_name, password_hash FROM User WHERE email = ?",
        (email,),
    )

    # Same message for a wrong email and a wrong password, so the page
    # doesn't tell strangers which emails have accounts. Emails that don't
    # exist are counted too, so the lock looks the same for them.
    if not rows or not passwords.verify_password(info.password, rows[0]["password_hash"]):
        count_failure(FAILED_LOGINS, (address, email), MAX_LOGIN_FAILURES)
        count_failure(FAILED_BY_IP, address, MAX_IP_FAILURES)
        raise HTTPException(status_code=401, detail="Email or password is wrong")

    # correct login: forget the wrong tries, then give the browser a session ticket
    FAILED_LOGINS.pop((address, email), None)
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = (rows[0]["user_id"], time.time() + SESSION_HOURS * 3600)
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax",
                        max_age=SESSION_HOURS * 3600)

    return {"user_id": rows[0]["user_id"], "first_name": rows[0]["first_name"]}

@app.post("/api/logout")
def logout(request: Request, response: Response):
    # Throw away the ticket on the server, then tell the browser to forget it too
    token = request.cookies.get(SESSION_COOKIE)
    SESSIONS.pop(token, None)
    simulations.stop_for_session(token)   # their simulation stops too
    response.delete_cookie(SESSION_COOKIE)
    return {"message": "Logged out"}

@app.post("/api/recover-email")
def recover_email(info: PhoneInfo):
    """POST /api/recover-email: finds the account email for a phone number.

    Args:
        info (PhoneInfo): the phone number, in any format.

    Returns:
        dict: {"email": the account's email}.

    Raises:
        HTTPException: 404 no account has that number, 500 database error.
    """
    # Backend DB: is phone number in system
    phone = clean_phone(info.phone_number)
    rows = run("SELECT email FROM User WHERE phone_number = ?", (phone,)) if phone else []

    if not rows:
        raise HTTPException(status_code=404, detail="That phone number is not in our system")

    return {"email": rows[0]["email"]}


@app.post("/api/recover-password")
def recover_password(info: PasswordRecoveryInfo):
    """POST /api/recover-password: starts a password reset.

    The email and phone number must belong to the same account. A one-time
    reset link, valid for RESET_MINUTES, is emailed (see mailer.py), or
    printed in the server terminal if email is not set up.

    Args:
        info (PasswordRecoveryInfo): email and phone number.

    Returns:
        dict: {"message": confirmation that the email was sent}.

    Raises:
        HTTPException: 404 no matching account, 500 database or mail error.
    """
    # Backend DB: is email in system (and does the phone number match it)
    email = clean_email(info.email)
    phone = clean_phone(info.phone_number)
    rows = run(
        "SELECT user_id FROM User WHERE email = ? AND phone_number = ?",
        (email, phone),
    ) if email and phone else []

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="No account matches that email and phone number",
        )

    # Email the reset link if mail settings exist (see mailer.py); otherwise
    # the link goes to the uvicorn terminal instead of an inbox.
    token = secrets.token_urlsafe(32)
    RESET_TOKENS[token] = (rows[0]["user_id"], time.time() + RESET_MINUTES * 60)

    try:
        sent = mailer.send_reset_email(email, token, RESET_MINUTES)
    except OSError:
        # the mail server wouldn't take it: forget the token, show the Server Error box
        del RESET_TOKENS[token]
        raise HTTPException(status_code=500, detail="Server error: could not send the reset email")

    if not sent:
        # no email settings: print the link here instead (same as before)
        print(f"[password reset] {email}: http://127.0.0.1:8000/reset-password?token={token}")

    return {"message": f"An email to reset your password was sent to {email}"}


class ResetInfo(BaseModel):
    token: str = ""
    password: str = ""
    password_confirm: str = ""


@app.get("/reset-password")
def reset_page():
    return FileResponse(STATIC / "reset.html")


@app.post("/api/reset-password")
def reset_password(info: ResetInfo):
    entry = RESET_TOKENS.get(info.token)
    if entry is None or entry[1] < time.time():
        RESET_TOKENS.pop(info.token, None)
        raise HTTPException(status_code=400, detail="This reset link is invalid or has expired")
    if len(info.password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(status_code=400, detail=f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
    if info.password != info.password_confirm:
        raise HTTPException(status_code=400, detail="Passwords do not match")

    user_id = entry[0]
    try:
        conn = db.connect()
        try:
            with conn:
                conn.execute("UPDATE User SET password_hash = ? WHERE user_id = ?",
                             (passwords.hash_password(info.password), user_id))
        finally:
            conn.close()
    except sqlite3.Error:
        raise HTTPException(status_code=500, detail="Server error: could not save the new password")

    del RESET_TOKENS[info.token]          # a link only works once
    for key in [k for k, (u, _) in SESSIONS.items() if u == user_id]:
        del SESSIONS[key]                 # log out anyone already signed in as them
        simulations.stop_for_session(key)  # and stop what they were running
    return {"message": "Password changed"}


@app.post("/api/register", status_code=201)
def register(info: RegistrationInfo):
    """POST /api/register: creates an account.

    Checks, in order: every field is filled in; the email is valid and both
    emails match; the password is at least MIN_PASSWORD_LENGTH characters and
    both passwords match; the phone number has 10 to 15 digits; the email and
    phone number are not already used. The password is stored hashed.

    Args:
        info (RegistrationInfo): the registration form.

    Returns:
        dict: {"message": "Account created"} (HTTP 201).

    Raises:
        HTTPException: 400 missing or invalid fields, 409 email or phone
        already taken, 500 database error. 400 and 409 carry
        {"message", "fields"} naming each bad field.
    """
    # Backend DB, first box: check all info is filled out and valid
    fields = {
        "first_name": info.first_name.strip(),
        "last_name": info.last_name.strip(),
        "email": clean_email(info.email),
        "email_confirm": clean_email(info.email_confirm),
        "password": info.password,
        "password_confirm": info.password_confirm,
        "phone_number": clean_phone(info.phone_number),
    }

    missing = [name for name, value in fields.items() if not value]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={"message": "Not all the registration info was filled out", "fields": missing},
        )

    problems = {}
    if not EMAIL_PATTERN.match(fields["email"]):
        problems["email"] = "Enter a valid email address"
    if fields["email"] != fields["email_confirm"]:
        problems["email_confirm"] = "Emails do not match"
    if len(fields["password"]) < MIN_PASSWORD_LENGTH:
        problems["password"] = f"Password must be at least {MIN_PASSWORD_LENGTH} characters"
    if fields["password"] != fields["password_confirm"]:
        problems["password_confirm"] = "Passwords do not match"
    if not 10 <= len(fields["phone_number"]) <= 15:
        problems["phone_number"] = "Enter a 10 to 15 digit phone number"

    if problems:
        raise HTTPException(
            status_code=400,
            detail={"message": "Some of the registration info is not valid", "fields": problems},
        )

    # Backend DB, first box: check the info is not already taken
    taken = {}
    if run("SELECT 1 FROM User WHERE email = ?", (fields["email"],)):
        taken["email"] = "That email already has an account"
    if run("SELECT 1 FROM User WHERE phone_number = ?", (fields["phone_number"],)):
        taken["phone_number"] = "That phone number already has an account"

    if taken:
        raise HTTPException(
            status_code=409,
            detail={"message": "Registration info inputted is already taken", "fields": taken},
        )

    # Backend DB, second box: upload the registration info to the server.
    # The schema needs a username, so the email doubles as one.
    try:
        conn = db.connect()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO User (username, email, password_hash, first_name, "
                    "last_name, phone_number, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        fields["email"],
                        fields["email"],
                        passwords.hash_password(fields["password"]),
                        fields["first_name"],
                        fields["last_name"],
                        fields["phone_number"],
                        db.now(),
                    ),
                )
        finally:
            conn.close()
    except sqlite3.IntegrityError:
        # Someone registered the same email or phone a split second earlier
        raise HTTPException(
            status_code=409,
            detail={"message": "Registration info inputted is already taken", "fields": {}},
        )
    except sqlite3.Error:
        raise HTTPException(status_code=500, detail="Server error: could not save the account")

    return {"message": "Account created"}
