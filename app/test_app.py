"""Checks for the DELTA app: login, logout, per-user data, the lockout,
password reset, the reset email, simulations running side by side, and the
security features (password rules, headers, same-site check, the security
log, and the simulation window carried through the website's port).

    cd app
    python3 test_app.py

Every test builds its own scratch database in a temp folder, so your
delta.db is never touched, and no real email is ever sent.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

# Point the app at a scratch database BEFORE it gets imported, and make sure
# a real email setup on this computer can't leak into the tests.
TEMP = tempfile.TemporaryDirectory()
os.environ["DELTA_DB"] = str(Path(TEMP.name) / "test.db")
os.environ["DELTA_SECURITY_LOG"] = str(Path(TEMP.name) / "security.log")
for name in list(os.environ):
    if name.startswith("DELTA_SMTP") or name == "DELTA_BASE_URL":
        del os.environ[name]

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "database"))

import db
import import_run
import seed
from fastapi.testclient import TestClient

import main
import simulations
from test_import_run import fake_memory_folder, solid_layer, with_block, write_grid

ALL_SIMULATIONS = dict(simulations.SIMULATIONS)    # before any test swaps it for a fake

DEMO = {"email": "demo@example.com", "password": "demo1234"}
DEMO_PHONE = "5555550100"


def login(client, email, password):
    return client.post("/api/login", json={"email": email, "password": password})


def register(client, email, password="violet tangerine harbor", phone="5555550199"):
    return client.post("/api/register", json={
        "first_name": "Test", "last_name": "User",
        "email": email, "email_confirm": email,
        "password": password, "password_confirm": password,
        "phone_number": phone,
    })


def ask_for_reset(client, email=DEMO["email"], phone=DEMO_PHONE):
    """Press "forgot password". Returns the response and what got printed."""
    printed = StringIO()
    with redirect_stdout(printed):
        response = client.post("/api/recover-password",
                               json={"email": email, "phone_number": phone})
    return response, printed.getvalue()


def new_password(client, token, password, confirm=None):
    return client.post("/api/reset-password", json={
        "token": token, "password": password,
        "password_confirm": password if confirm is None else confirm,
    })


class AppTest(unittest.TestCase):
    def setUp(self):
        # a fresh database and a clean slate for everything the app keeps in memory
        db.init_db(reset=True).close()
        conn = db.connect()
        seed.seed(conn)
        conn.commit()
        conn.close()

        main.SESSIONS.clear()
        main.FAILED_LOGINS.clear()
        main.FAILED_BY_IP.clear()
        main.RESET_TOKENS.clear()
        self.client = TestClient(main.app)

    def login_demo(self):
        response = login(self.client, **DEMO)
        self.assertEqual(response.status_code, 200)


class LoginAndLogout(AppTest):
    def test_login_page_is_the_default_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Log in", response.text)

    def test_dashboard_sends_you_to_login_without_a_ticket(self):
        response = self.client.get("/dashboard", follow_redirects=False)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/")

    def test_right_login_opens_the_dashboard(self):
        self.login_demo()
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Log out", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_wrong_password_and_unknown_email_look_the_same(self):
        wrong = login(self.client, DEMO["email"], "nope")
        unknown = login(self.client, "nobody@example.com", "nope")
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(unknown.status_code, 401)
        self.assertEqual(wrong.json(), unknown.json())

    def test_logout_locks_the_dashboard_and_data_again(self):
        self.login_demo()
        self.assertEqual(self.client.post("/api/logout").status_code, 200)
        self.assertEqual(self.client.get("/dashboard", follow_redirects=False).status_code, 307)
        self.assertEqual(self.client.get("/api/drones").status_code, 401)

    def test_logged_out_data_and_simulation_endpoints_return_401(self):
        for method, url in [
            ("get", "/api/drones"), ("get", "/api/me"), ("get", "/api/sessions"),
            ("get", "/api/sessions/2/changes"), ("get", "/api/sessions/2/map"),
            ("get", "/api/sessions/2/objects"),
            ("get", "/api/simulations"), ("get", "/api/simulations/run"),
            ("post", "/api/simulations/stop"),
        ]:
            with self.subTest(url=url):
                self.assertEqual(getattr(self.client, method)(url).status_code, 401)

    def test_an_expired_ticket_is_refused(self):
        self.login_demo()
        for token, (user_id, _) in list(main.SESSIONS.items()):
            main.SESSIONS[token] = (user_id, time.time() - 1)
        self.assertEqual(self.client.get("/api/drones").status_code, 401)
        self.assertEqual(self.client.get("/dashboard", follow_redirects=False).status_code, 307)
        self.assertEqual(main.SESSIONS, {})  # the dead ticket was thrown away


class EachUserSeesOnlyTheirOwnData(AppTest):
    def test_demo_user_sees_their_drone_and_scans(self):
        self.login_demo()
        drones = self.client.get("/api/drones").json()
        self.assertEqual([d["serial_number"] for d in drones], ["DELTA-SIM-0001"])
        sessions = self.client.get("/api/sessions").json()
        self.assertEqual([s["session_id"] for s in sessions], [2, 1])  # newest first
        # what the page's scan picker shows for each: how many changes, how many maps,
        # and whether there is a map picture (the demo scans have none)
        self.assertEqual([(s["change_count"], s["map_count"], s["picture_count"]) for s in sessions],
                         [(4, 1, 0), (0, 1, 0)])
        self.assertEqual(self.client.get("/api/sessions/2/map").status_code, 404)
        # the demo scans were not saved from a run, so they are not compared with each other
        self.assertEqual([(s["saved_map"], s["compared_with"], s["compared_ok"]) for s in sessions],
                         [(False, None, False), (False, None, False)])
        changes = self.client.get("/api/sessions/2/changes")
        self.assertEqual(changes.status_code, 200)
        self.assertEqual(len(changes.json()), 4)

    def test_a_new_user_sees_an_empty_dashboard(self):
        self.assertEqual(register(self.client, "new@example.com").status_code, 201)
        self.assertEqual(login(self.client, "new@example.com", "violet tangerine harbor").status_code, 200)
        self.assertEqual(self.client.get("/api/drones").json(), [])
        self.assertEqual(self.client.get("/api/sessions").json(), [])

    def test_me_says_who_is_logged_in(self):
        self.login_demo()
        response = self.client.get("/api/me")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "first_name": "Demo", "last_name": "User", "email": DEMO["email"],
        })  # no password hash in here

    def test_me_is_each_users_own_info(self):
        register(self.client, "new@example.com")
        login(self.client, "new@example.com", "violet tangerine harbor")
        me = self.client.get("/api/me").json()
        self.assertEqual(me["email"], "new@example.com")
        self.assertEqual(me["first_name"], "Test")

    def test_somebody_elses_scan_is_not_found(self):
        register(self.client, "new@example.com")
        login(self.client, "new@example.com", "violet tangerine harbor")
        response = self.client.get("/api/sessions/2/changes")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Scan not found")
        self.assertEqual(self.client.get("/api/sessions/999/changes").status_code, 404)
        self.assertEqual(self.client.get("/api/sessions/2/objects").status_code, 404)

    def test_a_scan_lists_the_objects_it_remembered(self):
        self.login_demo()
        sessions = self.client.get("/api/sessions").json()
        objects = self.client.get("/api/sessions/2/objects")
        self.assertEqual(objects.status_code, 200)
        listed = objects.json()
        self.assertEqual(len(listed), sessions[0]["object_count"])
        self.assertTrue(all({"label", "x", "y", "z", "confidence"} <= set(o) for o in listed))
        self.assertEqual([o["label"] for o in listed], sorted(o["label"] for o in listed))


class Lockout(AppTest):
    def wrong_tries(self, email, count):
        return [login(self.client, email, "wrong").status_code for _ in range(count)]

    def test_five_wrong_tries_then_locked_even_for_the_right_password(self):
        self.assertEqual(self.wrong_tries(DEMO["email"], 5), [401] * 5)
        response = login(self.client, **DEMO)
        self.assertEqual(response.status_code, 429)
        self.assertIn("Too many wrong tries", response.json()["detail"])

    def test_unknown_emails_get_locked_too(self):
        self.assertEqual(self.wrong_tries("nobody@example.com", 6), [401] * 5 + [429])

    def test_a_right_login_resets_the_count(self):
        self.wrong_tries(DEMO["email"], 4)
        self.assertEqual(login(self.client, **DEMO).status_code, 200)
        self.assertEqual(self.wrong_tries(DEMO["email"], 4), [401] * 4)  # not locked
        self.assertEqual(login(self.client, **DEMO).status_code, 200)

    def test_the_lock_runs_out(self):
        self.wrong_tries(DEMO["email"], 5)
        main.FAILED_LOGINS[("testclient", DEMO["email"])]["locked_until"] = time.time() - 1
        self.assertEqual(login(self.client, **DEMO).status_code, 200)

    def test_one_email_being_locked_does_not_lock_another(self):
        register(self.client, "other@example.com")
        self.wrong_tries(DEMO["email"], 5)
        self.assertEqual(login(self.client, "other@example.com", "violet tangerine harbor").status_code, 200)

    def test_a_different_computer_is_not_locked_out(self):
        self.wrong_tries(DEMO["email"], 5)   # this computer is locked for that email
        elsewhere = TestClient(main.app, client=("10.0.0.2", 50000))
        self.assertEqual(login(elsewhere, **DEMO).status_code, 200)

    def test_twenty_wrong_tries_from_one_computer_lock_that_computer(self):
        for number in range(20):
            self.assertEqual(login(self.client, f"nobody{number}@example.com", "wrong").status_code, 401)
        # each email was only tried once, but the computer has had 20 wrong tries
        self.assertEqual(login(self.client, **DEMO).status_code, 429)

    def test_quiet_computers_are_forgotten(self):
        self.wrong_tries(DEMO["email"], 2)
        main.FAILED_LOGINS[("testclient", DEMO["email"])]["last_try"] = time.time() - 16 * 60
        login(self.client, "nobody@example.com", "wrong")   # any login clears out old entries
        self.assertNotIn(("testclient", DEMO["email"]), main.FAILED_LOGINS)


class PasswordReset(AppTest):
    def test_unknown_email_or_wrong_phone_gets_the_same_answer(self):
        # The same answer as a match, so the form can't tell anyone which emails have accounts
        right = ask_for_reset(self.client)[0]
        main.RESET_TOKENS.clear()
        for response, printed in (ask_for_reset(self.client, "nobody@example.com"),
                                  ask_for_reset(self.client, phone="5555550111")):
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), right.json())
            self.assertNotIn("reset-password?token=", printed)
        self.assertEqual(main.RESET_TOKENS, {})

    def test_without_email_settings_the_link_is_printed(self):
        response, printed = ask_for_reset(self.client)
        self.assertEqual(response.status_code, 200)
        self.assertIn("/reset-password?token=", printed)
        self.assertEqual(len(main.RESET_TOKENS), 1)

    def test_the_link_changes_the_password_once(self):
        ask_for_reset(self.client)
        token = next(iter(main.RESET_TOKENS))
        self.assertEqual(self.client.get("/reset-password").status_code, 200)
        self.assertEqual(new_password(self.client, token, "brand new lantern 77").status_code, 200)
        self.assertEqual(login(self.client, **DEMO).status_code, 401)  # old one is dead
        self.assertEqual(login(self.client, DEMO["email"], "brand new lantern 77").status_code, 200)
        self.assertEqual(new_password(self.client, token, "another123").status_code, 400)

    def test_bad_new_passwords_are_refused_and_the_link_survives(self):
        ask_for_reset(self.client)
        token = next(iter(main.RESET_TOKENS))
        self.assertEqual(new_password(self.client, token, "short").status_code, 400)
        self.assertEqual(new_password(self.client, token, "password1234").status_code, 400)      # common
        self.assertEqual(new_password(self.client, token, "demo of the year").status_code, 400)  # their name
        self.assertEqual(new_password(self.client, token, "quiet orbit lemonade", "different").status_code, 400)
        self.assertEqual(new_password(self.client, token, "quiet orbit lemonade").status_code, 200)

    def test_an_expired_or_made_up_link_is_refused(self):
        ask_for_reset(self.client)
        token = next(iter(main.RESET_TOKENS))
        user_id, _ = main.RESET_TOKENS[token]
        main.RESET_TOKENS[token] = (user_id, time.time() - 1)
        self.assertEqual(new_password(self.client, token, "brand new lantern 77").status_code, 400)
        self.assertEqual(new_password(self.client, "made-up", "brand new lantern 77").status_code, 400)
        self.assertEqual(login(self.client, **DEMO).status_code, 200)  # nothing changed

    def test_a_reset_logs_out_browsers_that_were_signed_in(self):
        other_browser = TestClient(main.app)
        self.assertEqual(login(other_browser, **DEMO).status_code, 200)
        ask_for_reset(self.client)
        new_password(self.client, next(iter(main.RESET_TOKENS)), "brand new lantern 77")
        self.assertEqual(other_browser.get("/api/drones").status_code, 401)


class FakeSMTP:
    """Stands in for a mail server and remembers what it was asked to do."""
    last = None

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.tls, self.logged_in, self.message = host, port, False, None, None
        FakeSMTP.last = self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starttls(self):
        self.tls = True

    def login(self, user, password):
        self.logged_in = (user, password)

    def send_message(self, message):
        self.message = message


class ResetEmail(AppTest):
    def settings(self, **extra):
        values = {"DELTA_SMTP_HOST": "smtp.example.com", "DELTA_SMTP_USER": "sender@example.com",
                  "DELTA_SMTP_PASSWORD": "app-password", "DELTA_BASE_URL": "https://delta.example.com/"}
        values.update(extra)
        return mock.patch.dict(os.environ, values)

    def test_the_email_has_the_right_parts_and_the_link_works(self):
        with self.settings(), mock.patch("smtplib.SMTP", FakeSMTP):
            response, printed = ask_for_reset(self.client)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("reset-password?token", printed)  # emailed, not printed

        server = FakeSMTP.last
        self.assertEqual((server.host, server.port), ("smtp.example.com", 587))
        self.assertTrue(server.tls)
        self.assertEqual(server.logged_in, ("sender@example.com", "app-password"))

        message = server.message
        self.assertEqual(message["To"], DEMO["email"])
        self.assertEqual(message["From"], "sender@example.com")
        self.assertEqual(message["Subject"], "Reset your DELTA password")

        body = message.get_content()
        self.assertIn("15 minutes", body)
        found = re.search(r"https://delta\.example\.com/reset-password\?token=([\w-]+)", body)
        self.assertIsNotNone(found)
        self.assertEqual(new_password(self.client, found.group(1), "brand new lantern 77").status_code, 200)

    def test_a_mail_server_that_is_not_there_gives_a_500_and_no_usable_link(self):
        with self.settings(DELTA_SMTP_HOST="127.0.0.1", DELTA_SMTP_PORT="1"):
            response, printed = ask_for_reset(self.client)
        self.assertEqual(response.status_code, 500)
        self.assertIn("could not send the reset email", response.json()["detail"])
        self.assertEqual(main.RESET_TOKENS, {})
        self.assertNotIn("reset-password?token", printed)


# Stand-ins for the real simulations: plain Python, so these run anywhere.
WAIT_A_MINUTE = [sys.executable, "-u", "-c",
                 "import sys, time; print('slot', sys.argv[1], 'run', sys.argv[2], 'port', sys.argv[3]); "
                 "time.sleep(60)", "{slot}", "{run}", "{brain_port}"]

FAKE_FLIGHT = ["-c",
               "import json, pathlib, sys; out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True); "
               "(out / 'report.json').write_text(json.dumps({'hover_minutes_on_4s2p': 14.3, "
               "'energy_wh': 5.64, 'real_time_factor': 7.0, 'steps': [{'name': 'take off', "
               "'seconds': 3.0, 'mean_watts': 420.0, 'max_tilt_deg': 3.2}]})); "
               "(out / 'flight.png').write_bytes(b'PNG fake')", "{out}"]

FAKES = {
    "wait": {"kind": "command", "title": "Wait", "command": WAIT_A_MINUTE,
             "description": "", "interactive": False},
    "flight": {"kind": "twin", "title": "Flight", "args": FAKE_FLIGHT, "results": True,
               "description": "", "interactive": False},
}


class SimulationsSideBySide(AppTest):
    """Each login session runs its own simulation, up to 3 on the server."""

    def setUp(self):
        super().setUp()
        self.twin_out = tempfile.TemporaryDirectory()
        patches = [
            mock.patch.dict(simulations.SIMULATIONS, FAKES, clear=True),
            mock.patch.object(simulations, "twin_python_command", return_value=[sys.executable]),
            mock.patch.object(simulations, "TWIN_DIR", Path(self.twin_out.name)),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.stop_everything)

    def stop_everything(self):
        simulations.stop_on_shutdown()
        deadline = time.time() + 10
        while time.time() < deadline and any(
                run["process"] and run["process"].poll() is None for run in simulations._runs.values()):
            time.sleep(0.05)
        time.sleep(0.2)  # the reader threads finish up
        simulations._runs.clear()
        self.twin_out.cleanup()

    def browser(self, email=DEMO["email"], password=DEMO["password"]):
        """A browser of its own (its own cookie), logged in."""
        client = TestClient(main.app)
        self.assertEqual(login(client, email, password).status_code, 200)
        return client

    def wait_for(self, client, *statuses, seconds=10):
        deadline = time.time() + seconds
        while time.time() < deadline:
            run = client.get("/api/simulations/run").json()["run"]
            if run and run["status"] in statuses and (run["line_count"] or "running" not in statuses):
                return run
            time.sleep(0.05)
        self.fail(f"never reached {statuses}: {run}")

    def test_three_sessions_run_at_once_each_with_its_own_slot(self):
        register(self.client, "second@example.com")
        browsers = [self.browser(), self.browser(), self.browser("second@example.com", "violet tangerine harbor")]

        for client in browsers:
            self.assertEqual(client.post("/api/simulations/wait/start").status_code, 200)

        runs = [self.wait_for(client, "running") for client in browsers]
        self.assertEqual(sorted(run["slot"] for run in runs), [1, 2, 3])
        for run in runs:
            # what the run was told matches its slot: its own map name and brain port
            self.assertEqual(run["lines"], [f"slot {run['slot']} run web-{run['slot']} port {47599 + run['slot']}"])
            self.assertEqual(run["server_running"], 3)

        # A fourth is refused while three run...
        fourth = self.browser()
        response = fourth.post("/api/simulations/wait/start")
        self.assertEqual(response.status_code, 503)
        self.assertIn("already running 3", response.json()["detail"])

        # ...and gets the freed slot once one stops
        self.assertEqual(browsers[1].post("/api/simulations/stop").status_code, 200)
        freed = self.wait_for(browsers[1], "stopped")["slot"]
        self.assertEqual(fourth.post("/api/simulations/wait/start").json()["slot"], freed)

    def test_a_session_sees_and_stops_only_its_own_run(self):
        mine, theirs = self.browser(), self.browser()
        mine.post("/api/simulations/wait/start")
        theirs.post("/api/simulations/wait/start")
        self.wait_for(mine, "running")
        self.wait_for(theirs, "running")

        mine.post("/api/simulations/stop")
        self.wait_for(mine, "stopped")
        self.assertEqual(theirs.get("/api/simulations/run").json()["run"]["status"], "running")

    def test_one_run_at_a_time_per_session(self):
        client = self.browser()
        client.post("/api/simulations/wait/start")
        response = client.post("/api/simulations/wait/start")
        self.assertEqual(response.status_code, 409)

    def test_logging_out_stops_that_sessions_run_and_frees_its_slot(self):
        leaving, staying = self.browser(), self.browser()
        leaving.post("/api/simulations/wait/start")
        staying.post("/api/simulations/wait/start")
        self.wait_for(leaving, "running")
        process = next(run["process"] for run in simulations._runs.values() if run["slot"] == 1)

        leaving.post("/api/logout")
        process.wait(timeout=10)
        deadline = time.time() + 5
        while time.time() < deadline and len(simulations._runs) > 1:
            time.sleep(0.05)
        self.assertEqual(len(simulations._runs), 1)
        self.assertEqual(staying.get("/api/simulations/run").json()["run"]["status"], "running")

    def test_a_password_reset_stops_the_runs_of_the_browsers_it_logs_out(self):
        client = self.browser()
        client.post("/api/simulations/wait/start")
        self.wait_for(client, "running")
        process = next(iter(simulations._runs.values()))["process"]

        _, printed = ask_for_reset(self.client)
        token = re.search(r"token=([\w-]+)", printed).group(1)
        self.assertEqual(new_password(self.client, token, "brand new lantern 77").status_code, 200)
        self.assertIsNotNone(process.wait(timeout=10))

    def test_the_twin_flight_shows_its_numbers_and_plot_to_its_own_session_only(self):
        mine, theirs = self.browser(), self.browser()
        mine.post("/api/simulations/flight/start")
        run = self.wait_for(mine, "finished")

        self.assertIn(["Hover time on the 4S2P battery", "14.3 min"], run["results"]["summary"])
        self.assertEqual(run["results"]["steps"][0]["name"], "take off")
        picture = mine.get(run["results"]["picture"])
        self.assertEqual(picture.status_code, 200)
        self.assertEqual(picture.headers["content-type"], "image/png")
        self.assertEqual(theirs.get(run["results"]["picture"]).status_code, 404)


# What DELTA does when the page stops it: save its map, then quit. This stand-in
# copies a ready-made map folder to the place DELTA would write it.
FAKE_DELTA = [sys.executable, "-c", """
import shutil, signal, sys, time
template, memory = sys.argv[1], sys.argv[2]
def save_and_quit(*_):
    shutil.copytree(template, memory, copy_function=shutil.copy, dirs_exist_ok=True)   # the run folder is reused
    sys.exit(0)
signal.signal(signal.SIGTERM, save_and_quit)
print("ready", flush=True)
time.sleep(60)
"""]


class DeltaMapsAreSaved(AppTest):
    """A finished DELTA run is saved to the account of the user who started it."""

    browser = SimulationsSideBySide.browser
    wait_for = SimulationsSideBySide.wait_for
    stop_everything = SimulationsSideBySide.stop_everything

    def setUp(self):
        super().setUp()
        self.twin_out = tempfile.TemporaryDirectory()      # stop_everything cleans this up
        self.sim_dir = Path(self.twin_out.name)
        # laid out like a real run: memory/<scene>/<pose source>/ holds the map
        fake_memory_folder(self.sim_dir / "template" / "102816036" / "rtabmap")
        delta = {"kind": "command", "title": "DELTA", "cwd": str(self.sim_dir),
                 "command": FAKE_DELTA + [str(self.sim_dir / "template"), "outputs/runs/{run}/memory"],
                 "description": "", "interactive": False}
        patches = [
            mock.patch.dict(simulations.SIMULATIONS, {"delta": delta}, clear=True),
            mock.patch.object(simulations, "SIMULATION_DIR", self.sim_dir),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.stop_everything)

    def scans(self, client):
        return [s["session_id"] for s in client.get("/api/sessions").json()]

    def run_and_stop(self, client):
        client.post("/api/simulations/delta/start")
        self.wait_for(client, "running")
        client.post("/api/simulations/stop")
        return self.wait_for(client, "stopped")

    def test_the_map_of_a_stopped_run_shows_up_as_a_new_scan(self):
        client = self.browser()
        before = self.scans(client)
        run = self.run_and_stop(client)
        after = self.scans(client)
        self.assertEqual(len(after), len(before) + 1)
        self.assertEqual(after[0], max(after))                      # newest first
        newest = client.get("/api/sessions").json()[0]
        self.assertEqual((newest["change_count"], newest["map_count"], newest["picture_count"]),
                         (0, 1, 1))                                   # a map and its picture, no changes yet
        self.assertIn(f"[website] Map saved to your account as scan {after[0]}.", run["lines"])

    def test_the_first_saved_map_is_the_baseline_and_the_next_is_compared_with_it(self):
        client = self.browser()
        self.run_and_stop(client)
        self.run_and_stop(client)
        second, first = client.get("/api/sessions").json()[:2]
        self.assertEqual((first["saved_map"], first["compared_with"], first["compared_ok"]),
                         (True, None, False))
        self.assertEqual((second["saved_map"], second["compared_with"], second["compared_ok"]),
                         (True, first["session_id"], True))
        self.assertEqual(second["compared_started_at"], first["started_at"])
        self.assertEqual(client.get(f"/api/sessions/{second['session_id']}/changes").json(), [])

    def test_a_map_from_a_different_start_is_marked_as_not_comparable(self):
        client = self.browser()
        self.run_and_stop(client)
        write_grid(self.sim_dir / "template" / "102816036" / "rtabmap",
                   solid_layer(), origin=(-3.0, -7.5))
        self.run_and_stop(client)
        second = client.get("/api/sessions").json()[0]
        self.assertTrue(second["saved_map"])
        self.assertIsNotNone(second["compared_with"])
        self.assertFalse(second["compared_ok"])

    def test_what_changed_between_two_runs_shows_up_in_the_changes_list(self):
        client = self.browser()
        self.run_and_stop(client)
        write_grid(self.sim_dir / "template" / "102816036" / "rtabmap",
                   with_block(solid_layer(), range(15, 19), range(25, 29)))
        self.run_and_stop(client)
        second, first = client.get("/api/sessions").json()[:2]
        self.assertEqual((first["change_count"], second["change_count"]), (0, 1))
        (change,) = client.get(f"/api/sessions/{second['session_id']}/changes").json()
        self.assertEqual(change["change_type"], "appeared")
        self.assertIsNone(change["label"])                          # not tied to an object
        self.assertEqual(change["description"], "Something appeared here, about 0.2 x 0.2 m")

    def test_the_change_map_has_the_picture_its_bounds_and_the_changes(self):
        client = self.browser()
        self.run_and_stop(client)
        write_grid(self.sim_dir / "template" / "102816036" / "rtabmap",
                   with_block(solid_layer(), range(15, 19), range(25, 29)))
        self.run_and_stop(client)
        scan = client.get("/api/sessions").json()[0]["session_id"]

        data = client.get(f"/api/sessions/{scan}/change-map").json()
        self.assertEqual(data["picture"], f"/api/sessions/{scan}/map")
        bounds = data["bounds"]
        self.assertLess(bounds["x0"], bounds["x1"])
        self.assertLess(bounds["y0"], bounds["y1"])
        (change,) = data["changes"]
        self.assertEqual((change["change_type"], change["width"], change["height"]), ("appeared", 0.2, 0.2))
        self.assertTrue(bounds["x0"] <= change["x"] <= bounds["x1"] and bounds["y0"] <= change["y"] <= bounds["y1"],
                        "the change is outside its own map picture")

        # Worked out again (and kept) for a scan saved before map.json existed
        kept = import_run.saved_runs_dir() / f"session-{scan}" / "map.json"
        kept.unlink()
        self.assertEqual(client.get(f"/api/sessions/{scan}/change-map").json()["bounds"], bounds)
        self.assertTrue(kept.is_file())

        register(self.client, "other@example.com")
        other = self.browser("other@example.com", "violet tangerine harbor")
        self.assertEqual(other.get(f"/api/sessions/{scan}/change-map").status_code, 404)

    def test_a_move_is_drawn_from_where_it_was(self):
        conn = db.connect()
        with conn:
            conn.execute("UPDATE ChangeRecord SET change_type = 'moved', "
                         "description = 'Moved 1.4 m since the last scan (was at -2.5, 3.0)' "
                         "WHERE change_id = (SELECT MIN(change_id) FROM ChangeRecord WHERE current_session_id = 2)")
        conn.close()
        self.client.post("/api/login", json={"email": "demo@example.com", "password": "demo1234"})
        moved = [c for c in self.client.get("/api/sessions/2/change-map").json()["changes"]
                 if c["change_type"] == "moved"]
        self.assertTrue(moved and (moved[0]["from_x"], moved[0]["from_y"]) == (-2.5, 3.0))

    def test_the_change_map_script_is_served(self):
        script = self.client.get("/static/change_map.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("javascript", script.headers["content-type"])
        self.assertIn("window.ChangeMap", script.text)

    def test_the_saved_map_picture_can_be_fetched(self):
        client = self.browser()
        self.run_and_stop(client)
        scan = client.get("/api/sessions").json()[0]["session_id"]
        picture = client.get(f"/api/sessions/{scan}/map")
        self.assertEqual(picture.status_code, 200)
        self.assertEqual(picture.headers["content-type"], "image/png")
        self.assertEqual(picture.headers["cache-control"], "no-store")
        self.assertEqual(picture.content[:8], b"\x89PNG\r\n\x1a\n")

    def test_another_user_cannot_fetch_the_picture(self):
        client = self.browser()
        self.run_and_stop(client)
        scan = client.get("/api/sessions").json()[0]["session_id"]
        register(self.client, "other@example.com")
        other = self.browser("other@example.com", "violet tangerine harbor")
        self.assertEqual(other.get(f"/api/sessions/{scan}/map").status_code, 404)
        self.assertEqual(other.get("/api/sessions").json(), [])

    def test_a_picture_that_is_gone_or_points_outside_saved_runs_is_a_404(self):
        client = self.browser()
        self.run_and_stop(client)
        scan = client.get("/api/sessions").json()[0]["session_id"]
        self.assertEqual(client.get(f"/api/sessions/{scan}/map").status_code, 200)

        # a row that points outside saved_runs must not be served, even if the file exists
        secret = import_run.saved_runs_dir().parent / "secret.png"
        secret.write_bytes(b"not for you")
        conn = db.connect()
        with conn:
            conn.execute("UPDATE File SET storage_url = 'secret.png' "
                         "WHERE session_id = ? AND mime_type = 'image/png'", (scan,))
        conn.close()
        self.assertEqual(client.get(f"/api/sessions/{scan}/map").status_code, 404)

        # a file that was deleted from disk is a 404 too, not a crash
        conn = db.connect()
        with conn:
            conn.execute("UPDATE File SET storage_url = ? WHERE session_id = ? AND mime_type = 'image/png'",
                         (f"saved_runs/session-{scan}/map.png", scan))
        conn.close()
        (import_run.saved_runs_dir() / f"session-{scan}" / "map.png").unlink()
        self.assertEqual(client.get(f"/api/sessions/{scan}/map").status_code, 404)

    def test_another_user_does_not_see_it(self):
        register(self.client, "other@example.com")
        other = self.browser("other@example.com", "violet tangerine harbor")
        self.run_and_stop(self.browser())
        self.assertEqual(self.scans(other), [])

    def test_it_is_saved_for_the_user_even_if_they_logged_out_to_stop_it(self):
        client = self.browser()
        before = self.scans(client)
        client.post("/api/simulations/delta/start")
        self.wait_for(client, "running")
        process = next(iter(simulations._runs.values()))["process"]
        client.post("/api/logout")                         # stops the run; the ticket is gone
        process.wait(timeout=10)

        again = self.browser()
        deadline = time.time() + 10
        while time.time() < deadline and len(self.scans(again)) == len(before):
            time.sleep(0.05)
        self.assertEqual(len(self.scans(again)), len(before) + 1)

    def test_a_run_that_made_no_map_saves_nothing(self):
        shutil.rmtree(self.sim_dir / "template")           # DELTA has nothing to write
        client = self.browser()
        before = self.scans(client)
        run = self.run_and_stop(client)
        self.assertEqual(self.scans(client), before)
        self.assertIn("[website] No new map to save.", run["lines"])

    def test_the_self_driving_scan_moves_furniture_only_once_there_is_a_scan_to_compare(self):
        self.assertIn("delta-explore", simulations.SAVES_MAP)
        real = ALL_SIMULATIONS["delta-explore"]
        self.assertIn("--explore", real["command"])
        self.assertNotIn("--rearrange", real["command"])
        self.assertEqual(real["after_first_scan"], ["--rearrange", "random"])

        says_its_args = [sys.executable, "-c",
                         "import sys, time; print('args', sys.argv[1:], flush=True); time.sleep(60)"]
        explore = dict(simulations.SIMULATIONS["delta"], command=says_its_args + ["--fresh"],
                       after_first_scan=["--rearrange", "random"], starts_from_last_scan=True)
        put_back = []

        def restore(user_id, memory_dir):
            put_back.append(memory_dir)
            return 7

        client = self.browser()
        for has_one, expected in ((False, "args ['--fresh']"), (True, "args ['--rearrange', 'random']")):
            with mock.patch.dict(simulations.SIMULATIONS, {"delta-explore": explore}), \
                    mock.patch.object(simulations, "has_object_scan", lambda user_id: has_one), \
                    mock.patch.object(simulations, "restore_last_scan", restore):
                client.post("/api/simulations/delta-explore/start")
                deadline = time.time() + 10
                while time.time() < deadline and expected not in (client.get("/api/simulations/run").json()["run"] or {}).get("lines", []):
                    time.sleep(0.05)
                lines = client.get("/api/simulations/run").json()["run"]["lines"]
                client.post("/api/simulations/stop")
                self.wait_for(client, "stopped")
            self.assertIn(expected, lines)
            self.assertTrue(lines[0].startswith("[website] Furniture is moved" if has_one
                                                else "[website] First scan"), lines[0])
            if has_one:
                self.assertTrue(lines[1].startswith("[website] Starting from scan 7's map"), lines[1])
        self.assertEqual(len(put_back), 1, "the last scan's map is put back only once there is one")
        self.assertEqual(put_back[0].name, "memory")

    @unittest.skipUnless(Path("/proc").is_dir(), "reads /proc")
    def test_whatever_an_ended_run_left_holding_the_map_folder_is_stopped(self):
        memory = simulations._slot_memory(1)
        memory.mkdir(parents=True, exist_ok=True)
        lock = memory / ".in-use"
        lock.write_text("")
        # A leftover brain: still has the lock file open, in a group of its own
        leftover = subprocess.Popen(["sleep", "60"], stdin=open(lock), start_new_session=True)
        time.sleep(0.2)
        self.assertEqual(simulations._lock_holders(lock), [leftover.pid])
        self.assertEqual(simulations._free_slot(1, wait_seconds=0), 1)
        self.assertIsNotNone(leftover.wait(timeout=5))
        self.assertEqual(simulations._free_slot(1, wait_seconds=0), 0)     # nothing left

    def test_only_delta_runs_are_saved(self):
        other = dict(simulations.SIMULATIONS["delta"], title="Something else")
        with mock.patch.dict(simulations.SIMULATIONS, {"other": other}):
            client = self.browser()
            before = self.scans(client)
            client.post("/api/simulations/other/start")
            self.wait_for(client, "running")
            client.post("/api/simulations/stop")
            run = self.wait_for(client, "stopped")
        self.assertEqual(self.scans(client), before)
        self.assertFalse([line for line in run["lines"] if line.startswith("[website]")])

    def test_a_failed_save_does_not_stop_the_run_from_ending(self):
        client = self.browser()
        with mock.patch.object(simulations, "save_finished_run", side_effect=RuntimeError("boom")):
            run = self.run_and_stop(client)
        self.assertEqual(run["status"], "stopped")
        self.assertIn("[website] Could not save the map to your account: boom", run["lines"])

    def test_save_confirmation_is_the_final_output_line_and_names_the_scan(self):
        run = self.run_and_stop(self.browser())
        self.assertEqual(run["lines"][-1],
                         f"[website] Map saved to your account as scan {run['saved_scan_id']}.")
        self.assertIsInstance(run["saved_scan_id"], int)

    def test_recent_unchanged_map_from_previous_run_is_not_imported(self):
        memory = self.sim_dir / "outputs/runs/web-1/memory"
        fake_memory_folder(memory)
        recent = memory / "grid.npz"
        run = {"id": "delta", "slot": 1, "user_id": 1, "started_at": db.now(),
               "map_before": simulations._map_snapshot(1), "lines": [], "line_count": 0}
        with mock.patch.object(simulations, "save_finished_run") as save:
            simulations._save_map(run)
        save.assert_not_called()
        self.assertEqual(run["lines"], ["[website] No new map to save."])
        self.assertIsNone(run["saved_scan_id"])

    def test_recent_unchanged_map_in_nested_scene_folder_is_not_imported(self):
        memory = self.sim_dir / "outputs/runs/web-1/memory"
        fake_memory_folder(memory / "102816036/rtabmap")
        run = {"id": "delta", "slot": 1, "user_id": 1, "started_at": db.now(),
               "map_before": simulations._map_snapshot(1), "lines": [], "line_count": 0}
        with mock.patch.object(simulations, "save_finished_run") as save:
            simulations._save_map(run)
        save.assert_not_called()
        self.assertEqual(run["lines"], ["[website] No new map to save."])

    def test_removing_one_old_map_does_not_import_another_unchanged_map(self):
        memory = self.sim_dir / "outputs/runs/web-1/memory"
        old = memory / "111/rtabmap"
        fake_memory_folder(old)
        fake_memory_folder(memory / "222/rtabmap")
        run = {"id": "delta", "slot": 1, "user_id": 1, "started_at": db.now(),
               "map_before": simulations._map_snapshot(1), "lines": [], "line_count": 0}
        shutil.rmtree(old)
        with mock.patch.object(simulations, "save_finished_run") as save:
            simulations._save_map(run)
        save.assert_not_called()
        self.assertEqual(run["lines"], ["[website] No new map to save."])

    def test_updated_nested_map_is_imported_and_previous_map_is_ignored(self):
        memory = self.sim_dir / "outputs/runs/web-1/memory"
        folder = memory / "102816036/rtabmap"
        fake_memory_folder(folder)
        before = simulations._map_snapshot(1)
        folder.rename(folder.with_name("rtabmap.previous"))
        fake_memory_folder(folder)
        run = {"id": "delta", "slot": 1, "user_id": 1, "started_at": db.now(),
               "map_before": before, "lines": [], "line_count": 0}
        simulations._save_map(run)
        self.assertIsInstance(run["saved_scan_id"], int)
        self.assertEqual(run["lines"], [f"[website] Map saved to your account as scan {run['saved_scan_id']}."])

    def test_slot_remains_busy_until_map_import_and_final_message_are_complete(self):
        import threading

        client = self.browser()
        entered, release = threading.Event(), threading.Event()
        original = simulations.save_finished_run

        def delayed(*args):
            entered.set()
            self.assertTrue(release.wait(timeout=10))
            return original(*args)

        with mock.patch.object(simulations, "save_finished_run", side_effect=delayed):
            try:
                client.post("/api/simulations/delta/start")
                self.wait_for(client, "running")
                client.post("/api/simulations/stop")
                self.assertTrue(entered.wait(timeout=10))
                run = client.get("/api/simulations/run").json()["run"]
                self.assertEqual(run["status"], "stopping")
                self.assertEqual(run["server_running"], 1)
                self.assertIsNone(run["saved_scan_id"])
                self.assertEqual(client.post("/api/simulations/delta/start").status_code, 409)
            finally:
                release.set()
            run = self.wait_for(client, "stopped")
        self.assertEqual(run["server_running"], 0)
        self.assertTrue(run["lines"][-1].startswith("[website] Map saved to your account as scan "))

    def test_save_error_is_a_single_final_line(self):
        with mock.patch.object(simulations, "save_finished_run", side_effect=RuntimeError("database busy\ntry again")):
            run = self.run_and_stop(self.browser())
        self.assertEqual(run["lines"][-1], "[website] Could not save the map to your account: database busy try again")
        self.assertIsNone(run["saved_scan_id"])

    def test_viewer_cleanup_failure_does_not_lose_the_map(self):
        screen = mock.Mock()
        screen.stop.side_effect = RuntimeError("viewer exited")
        run = {"id": "delta", "process": mock.Mock(), "screen": screen, "slot": 1,
               "user_id": 1, "started_at": db.now(), "status": "stopping",
               "lines": [], "line_count": 0}
        run["process"].stdout = StringIO("DELTA finished\n")
        run["process"].wait.return_value = 0
        with mock.patch.object(simulations, "save_finished_run", return_value=3):
            simulations._read_output(run)
        self.assertEqual(run["status"], "stopped")
        self.assertEqual(run["lines"][-1], "[website] Map saved to your account as scan 3.")

    def test_the_website_hands_simulations_what_it_needs(self):
        self.assertIs(simulations.save_finished_run, import_run.import_run)
        self.assertIs(simulations.find_map_folder, import_run.find_map_folder)
        self.assertIsNone(simulations.user_for_session("no-such-ticket"))
        user_id = login(self.client, **DEMO).json()["user_id"]
        token = self.client.cookies.get(main.SESSION_COOKIE)
        self.assertEqual(simulations.user_for_session(token), user_id)


class PasswordRules(AppTest):
    """New passwords: 12+ characters, not common, not the person's name (passwords.py)."""

    def register_with(self, password):
        response = register(self.client, "new@example.com", password, phone="5555550123")
        return response.status_code, (response.json().get("detail") or {}).get("fields", {}).get("password")

    def test_weak_passwords_are_refused_at_registration(self):
        for weak in ("short1!", "password1234", "iloveyou2024!", "aaaaaaaaaaaa",
                     "abcdefghijkl", "test user rocks", "new@example.com!"):
            status, why = self.register_with(weak)
            self.assertEqual(status, 400, weak)
            self.assertTrue(why, weak)

    def test_a_long_unusual_password_is_fine(self):
        self.assertEqual(self.register_with("copper kettle midnight")[0], 201)

    def test_a_huge_password_is_refused_before_it_is_hashed(self):
        status, why = self.register_with("x" * 10000)
        self.assertEqual(status, 400)
        self.assertIn("at most", why)

    def test_an_old_weaker_hash_is_upgraded_at_login(self):
        import hashlib, passwords
        salt = bytes(16)
        old = "pbkdf2_sha256$200000$" + salt.hex() + "$" + hashlib.pbkdf2_hmac(
            "sha256", DEMO["password"].encode(), salt, 200000).hex()
        conn = db.connect()
        with conn:
            conn.execute("UPDATE User SET password_hash = ? WHERE email = ?", (old, DEMO["email"]))
        conn.close()

        self.login_demo()
        conn = db.connect()
        stored = conn.execute("SELECT password_hash FROM User WHERE email = ?", (DEMO["email"],)).fetchone()[0]
        conn.close()
        self.assertTrue(stored.startswith(f"pbkdf2_sha256${passwords.ITERATIONS}$"))
        self.assertFalse(passwords.needs_rehash(stored))
        self.assertEqual(login(TestClient(main.app), **DEMO).status_code, 200)   # still the same password


class ForgotEmail(AppTest):
    """The "forgot email" form no longer shows anyone the address."""

    def ask(self, phone):
        printed = StringIO()
        with redirect_stdout(printed):
            response = self.client.post("/api/recover-email", json={"phone_number": phone})
        return response, printed.getvalue()

    def test_the_answer_is_the_same_and_never_has_the_email(self):
        known, printed_known = self.ask(DEMO_PHONE)
        unknown, printed_unknown = self.ask("5555559999")
        self.assertEqual((known.status_code, unknown.status_code), (200, 200))
        self.assertEqual(known.json(), unknown.json())
        self.assertNotIn(DEMO["email"], known.text)
        # Without email settings, the address goes to the server terminal, as reset links do
        self.assertIn(DEMO["email"], printed_known)
        self.assertNotIn("@", printed_unknown)

    def test_with_email_settings_the_address_is_emailed_to_it(self):
        with mock.patch.object(main.mailer, "send_email_reminder", return_value=True) as sent:
            self.ask(DEMO_PHONE)
        sent.assert_called_once_with(DEMO["email"])


class WebSecurity(AppTest):
    """Headers, the same-site check, the cookie and the security log (security.py)."""

    def test_every_page_and_answer_has_the_security_headers(self):
        self.login_demo()
        for path in ("/", "/dashboard", "/user", "/api/me"):
            headers = self.client.get(path).headers
            self.assertIn("default-src 'self'", headers["content-security-policy"], path)
            self.assertIn("frame-ancestors 'self'", headers["content-security-policy"], path)
            self.assertEqual(headers["x-content-type-options"], "nosniff", path)
            self.assertEqual(headers["x-frame-options"], "SAMEORIGIN", path)
        self.assertEqual(self.client.get("/api/me").headers["cache-control"], "no-store")

    def test_a_change_asked_for_by_another_site_is_refused(self):
        self.login_demo()
        evil = {"Origin": "https://evil.example"}
        self.assertEqual(self.client.post("/api/logout", headers=evil).status_code, 403)
        self.assertEqual(self.client.get("/api/me").status_code, 200)        # still logged in
        self.assertEqual(self.client.post("/api/logout", headers={"Referer": "https://evil.example/page"}).status_code, 403)
        self.assertEqual(self.client.post("/api/logout", headers={"Origin": "null"}).status_code, 403)
        # From our own page (or from no page at all, like curl): fine
        self.assertEqual(self.client.post("/api/logout", headers={"Origin": "http://testserver"}).status_code, 200)

    def test_the_cookie_is_secure_on_https_only(self):
        plain = login(self.client, **DEMO).headers["set-cookie"]
        secure = login(TestClient(main.app, base_url="https://testserver"), **DEMO).headers["set-cookie"]
        for cookie in (plain, secure):
            self.assertIn("HttpOnly", cookie)
            self.assertIn("SameSite=lax", cookie)
        self.assertNotIn("Secure", plain)
        self.assertIn("Secure", secure)

    def test_logins_and_lockouts_are_logged_without_passwords(self):
        log = Path(os.environ["DELTA_SECURITY_LOG"])
        before = log.read_text() if log.exists() else ""
        for _ in range(main.MAX_LOGIN_FAILURES):
            login(self.client, DEMO["email"], "wrong-guess-123")
        lines = log.read_text()[len(before):]
        self.assertIn("event=login_failed", lines)
        self.assertIn("email=demo@example.com", lines)
        self.assertIn("event=lockout", lines)
        self.assertNotIn("wrong-guess-123", lines)


class ViewerThroughTheWebsite(AppTest):
    """A run's window, through /viewer/<port>/ behind login (viewer.py)."""

    def setUp(self):
        super().setUp()
        # noVNC's files: a stand-in folder
        self.novnc = Path(tempfile.mkdtemp())
        (self.novnc / "vnc.html").write_text("<title>noVNC</title>")
        (self.novnc / "app").mkdir()
        (self.novnc / "app" / "ui.js").write_text("// ui")
        os.environ["DELTA_NOVNC_DIR"] = str(self.novnc)

        # The "VNC server": echoes what it is sent, so the bridge can be checked
        import socket, threading
        self.vnc = socket.socket()
        self.vnc.bind(("127.0.0.1", 0))
        self.vnc.listen(1)

        def echo():
            try:
                connection, _ = self.vnc.accept()
                with connection:
                    while data := connection.recv(4096):
                        connection.sendall(data[::-1])
            except OSError:
                pass
        threading.Thread(target=echo, daemon=True).start()

        self.login_demo()
        token = self.client.cookies.get(main.SESSION_COOKIE)
        screen = mock.Mock(port=6080, vnc_port=self.vnc.getsockname()[1])
        simulations._runs[token] = {"status": "running", "screen": screen, "process": None}
        self.token = token

    def tearDown(self):
        simulations._runs.pop(self.token, None)
        os.environ.pop("DELTA_NOVNC_DIR", None)
        self.vnc.close()
        shutil.rmtree(self.novnc, ignore_errors=True)

    def test_the_owner_gets_novncs_files(self):
        self.assertEqual(self.client.get("/viewer/6080/vnc.html").text, "<title>noVNC</title>")
        self.assertEqual(self.client.get("/viewer/6080/app/ui.js").text, "// ui")

    def test_nobody_else_gets_them(self):
        self.assertEqual(TestClient(main.app).get("/viewer/6080/vnc.html").status_code, 404)   # not logged in
        register(self.client, "other@example.com")
        other = TestClient(main.app)
        login(other, "other@example.com", "violet tangerine harbor")
        self.assertEqual(other.get("/viewer/6080/vnc.html").status_code, 404)                   # not their run
        self.assertEqual(self.client.get("/viewer/6081/vnc.html").status_code, 404)             # no run there

    def test_nothing_outside_the_novnc_folder(self):
        secret = self.novnc.parent / "secret.txt"
        secret.write_text("no")
        for path in ("/viewer/6080/../secret.txt", "/viewer/6080/%2e%2e/secret.txt",
                     "/viewer/6080/..%2fsecret.txt", "/viewer/6080/app/../../secret.txt"):
            response = self.client.get(path)
            self.assertNotEqual(response.text, "no", path)

    def test_the_window_is_carried_both_ways(self):
        with self.client.websocket_connect("/viewer/6080/websockify", subprotocols=["binary"],
                                           headers={"Origin": "http://testserver"}) as socket_:
            self.assertEqual(socket_.accepted_subprotocol, "binary")
            socket_.send_bytes(b"RFB 003.008")
            self.assertEqual(socket_.receive_bytes(), b"800.300 BFR")

    def test_the_window_refuses_other_sites_and_other_people(self):
        from starlette.websockets import WebSocketDisconnect

        with self.assertRaises(WebSocketDisconnect) as refused:
            with self.client.websocket_connect("/viewer/6080/websockify",
                                               headers={"Origin": "https://evil.example"}) as socket_:
                socket_.receive_bytes()
        self.assertEqual(refused.exception.code, 1008)

        with self.assertRaises(WebSocketDisconnect):
            with TestClient(main.app).websocket_connect("/viewer/6080/websockify") as socket_:
                socket_.receive_bytes()


if __name__ == "__main__":
    unittest.main(verbosity=2)
