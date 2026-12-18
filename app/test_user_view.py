"""Checks for the user view (user_view.py and static/user.html).

    cd app
    python3 test_user_view.py

Like test_app.py, every test builds its own scratch database in a temp
folder, so your delta.db is never touched.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TEMP = tempfile.TemporaryDirectory()
os.environ["DELTA_DB"] = str(Path(TEMP.name) / "test.db")
os.environ["DELTA_SECURITY_LOG"] = str(Path(TEMP.name) / "security.log")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "database"))

import db
import seed
from fastapi.testclient import TestClient

import main
import user_view

DEMO = {"email": "demo@example.com", "password": "demo1234"}


def demo_user_id():
    conn = db.connect()
    try:
        return conn.execute("SELECT user_id FROM User WHERE email = ?", (DEMO["email"],)).fetchone()[0]
    finally:
        conn.close()


class UserViewTest(unittest.TestCase):
    def setUp(self):
        db.init_db(reset=True).close()
        conn = db.connect()
        seed.seed(conn)
        conn.commit()
        conn.close()
        main.SESSIONS.clear()
        main.FAILED_LOGINS.clear()
        main.FAILED_BY_IP.clear()
        user_view._drones.clear()
        user_view._paired.clear()
        self.client = TestClient(main.app)

    def login(self, client=None, **who):
        client = client or self.client
        response = client.post("/api/login", json=who or DEMO)
        self.assertEqual(response.status_code, 200)

    def connect(self, ssid, client=None):
        return (client or self.client).post("/api/user/connect", json={"ssid": ssid})


class PagesAndLogin(UserViewTest):
    def test_user_page_needs_a_login(self):
        response = self.client.get("/user", follow_redirects=False)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/")
        self.assertEqual(self.client.get("/api/user/drone").status_code, 401)
        self.assertEqual(self.connect(user_view.DEMO_SSID).status_code, 401)

    def test_both_views_say_which_one_they_are_and_link_to_the_other(self):
        self.login()
        user = self.client.get("/user")
        admin = self.client.get("/dashboard")
        self.assertEqual(user.status_code, 200)
        self.assertIn("User view", user.text)
        self.assertIn('href="/dashboard"', user.text)
        self.assertIn("Admin view", admin.text)
        self.assertIn('id="user-view-button"', admin.text)
        self.assertEqual(user.headers["cache-control"], "no-store")


class Pairing(UserViewTest):
    def test_nothing_is_connected_at_first(self):
        self.login()
        status = self.client.get("/api/user/drone").json()
        self.assertEqual(status["connection"], "none")
        self.assertIsNone(status["telemetry"])

    def test_empty_and_unknown_ssids_are_refused(self):
        self.login()
        self.assertEqual(self.connect("   ").status_code, 400)
        for ssid in ("NOT-A-DRONE", "DELTA-SIM-0001"):   # only the hard-coded one connects
            unknown = self.connect(ssid)
            self.assertEqual(unknown.status_code, 404)
            self.assertIn("label", unknown.json()["detail"])

    def test_the_ssid_connects_in_any_case_with_sensible_readings(self):
        self.login()
        response = self.connect(" " + user_view.DEMO_SSID.lower() + " ")
        self.assertEqual(response.status_code, 200)
        status = response.json()
        self.assertEqual(status["connection"], "connected")
        self.assertEqual(status["drone"]["ssid"], user_view.DEMO_SSID)
        t = status["telemetry"]
        self.assertTrue(0 <= t["battery"] <= 100)
        self.assertTrue(0 <= t["signal"] <= 100)
        self.assertIn(t["room"], user_view.ROOMS)
        self.assertFalse(t["active"])

    def test_pairing_is_pretend_and_never_touches_the_database(self):
        self.login()
        before = self.client.get("/api/drones").json()
        self.assertTrue(self.connect(user_view.DEMO_SSID).json()["paired"])    # first time: "paired"
        self.assertFalse(self.connect(user_view.DEMO_SSID).json()["paired"])   # after that: just connects
        self.assertEqual(self.client.get("/api/drones").json(), before)

    def test_each_account_gets_its_own_drone(self):
        self.login()
        self.connect(user_view.DEMO_SSID)
        other = TestClient(main.app)
        other.post("/api/register", json={
            "first_name": "Other", "last_name": "User",
            "email": "other@example.com", "email_confirm": "other@example.com",
            "password": "violet tangerine harbor", "password_confirm": "violet tangerine harbor",
            "phone_number": "5555550177",
        })
        self.login(other, email="other@example.com", password="violet tangerine harbor")
        self.assertEqual(other.get("/api/user/drone").json()["connection"], "none")
        self.assertEqual(self.connect(user_view.DEMO_SSID, other).json()["connection"], "connected")
        self.assertEqual(len(user_view._drones), 2)

    def test_disconnect_then_reconnect_keeps_the_same_drone(self):
        self.login()
        before = self.connect(user_view.DEMO_SSID).json()["telemetry"]
        off = self.client.post("/api/user/disconnect").json()
        self.assertEqual(off["connection"], "disconnected")
        self.assertIsNone(off["telemetry"])
        self.assertEqual(off["drone"]["ssid"], user_view.DEMO_SSID)

        back = self.client.post("/api/user/reconnect").json()
        self.assertEqual(back["connection"], "connected")
        self.assertEqual(back["telemetry"]["dock"], before["dock"])
        self.assertGreaterEqual(back["telemetry"]["battery"], before["battery"])  # it kept charging

    def test_reconnect_without_a_drone_is_refused(self):
        self.login()
        self.assertEqual(self.client.post("/api/user/reconnect").status_code, 409)


class Readings(UserViewTest):
    """The simulated drone, stepped through time directly."""

    def setUp(self):
        super().setUp()
        self.login()
        self.connect(user_view.DEMO_SSID)
        self.user = demo_user_id()
        self.drone = user_view._drones[self.user]
        self.start = self.drone["updated"]

    def status_at(self, seconds, flying):
        title = "DELTA (interactive)" if flying else None
        with mock.patch.object(user_view.simulations, "running_for_user", return_value=title):
            return user_view._status(self.user, now=self.start + seconds)

    def test_battery_drains_in_flight_and_charges_on_the_dock(self):
        self.drone["battery"] = 80.0
        flying = self.status_at(150, flying=True)["telemetry"]
        self.assertTrue(flying["active"])
        self.assertFalse(flying["charging"])
        self.assertEqual(flying["battery"], 70)          # 1% every 15 s
        self.assertIn("flight left", flying["battery_estimate"])

        docked = self.status_at(150 + 40, flying=False)["telemetry"]
        self.assertFalse(docked["active"])
        self.assertTrue(docked["charging"])
        self.assertEqual(docked["battery"], 80)          # 1% every 4 s

        full = self.status_at(150 + 40 + 600, flying=False)["telemetry"]
        self.assertEqual(full["battery"], 100)
        self.assertFalse(full["charging"])
        self.assertEqual(full["battery_estimate"], "Fully charged")

    def test_battery_never_goes_below_empty(self):
        self.drone["battery"] = 3.0
        self.assertEqual(self.status_at(3600, flying=True)["telemetry"]["battery"], 0)

    def test_in_flight_it_moves_only_between_neighbouring_rooms(self):
        room = self.drone["room"]
        for step in range(1, 40):
            t = self.status_at(step * 45, flying=True)["telemetry"]
            if t["room"] != room:
                self.assertIn(t["room"], user_view.NEIGHBOURS[room])
                room = t["room"]
            spot = user_view.ROOMS[t["room"]]
            self.assertTrue(spot["x"] <= t["position"]["x"] <= spot["x"] + spot["w"])
            self.assertTrue(0.8 <= t["position"]["z"] <= 1.8)

    def test_back_on_the_dock_after_a_flight(self):
        self.status_at(120, flying=True)
        t = self.status_at(125, flying=False)["telemetry"]
        self.assertEqual(t["room"], t["dock"])
        self.assertEqual(t["position"]["z"], 0)

    def test_a_dropped_link_in_flight_comes_back_by_itself(self):
        self.drone["signal"] = 0.0
        with mock.patch.object(user_view._random, "gauss", return_value=0.0), \
             mock.patch.object(user_view._random, "random", return_value=0.0):   # always the deep dip
            lost = self.status_at(2, flying=True)
        self.assertEqual(lost["connection"], "lost")
        self.assertEqual(lost["telemetry"]["signal_bars"], 0)
        back = self.status_at(2 + 30, flying=False)
        self.assertEqual(back["connection"], "connected")

    def test_weak_signal_is_reported_as_weak(self):
        self.drone["signal"] = 20.0
        with mock.patch.object(user_view._random, "gauss", return_value=0.0), \
             mock.patch.object(user_view._random, "random", return_value=1.0):
            t = self.status_at(0, flying=True)["telemetry"]
        self.assertTrue(t["weak"])

    def test_every_room_is_reachable_through_the_hallway(self):
        for name in user_view.ROOMS:
            if name != "Hallway":
                self.assertIn("Hallway", user_view.NEIGHBOURS[name])


if __name__ == "__main__":
    unittest.main()
