"""Phase 4 checks: unit tests, independent-path tests and validation tests.

    cd app
    python3 test_phase4.py          (or:  python3 -m unittest test_phase4 -v)

Three groups, in the same order as the Phase 4 report:

  2.1  Unit tests      FailedLoginCounting, ForgettingOldFailures (main.py)
                       ClassifyingCells, MapsLineUp, Regions, RegionCore,
                       FindingChanges (database/import_run.py)
  2.2  Path tests      LoginPaths: one test per independent path of login()
  3    Validation      LoginRequirement, ChangesRequirement

Like test_app.py, every test builds its own scratch database in a temp
folder, so your delta.db is never touched.
"""

import array
import shutil
import tempfile
import time
import unittest
from pathlib import Path

# test_app.py points the app at a scratch database and sets up sys.path,
# so it has to be imported before main / import_run.
from test_app import AppTest, DEMO, login, register

import db
import import_run
import main
from test_import_run import COLUMNS, solid_layer, with_block, write_grid


# =============================================================================
# 2.1  Unit tests: failed-login counting (main.py)
# =============================================================================

class FailedLoginCounting(unittest.TestCase):
    """count_failure(table, key, limit): one wrong try, and the lock at the limit."""

    def test_the_first_wrong_try_starts_a_count(self):
        table = {}
        main.count_failure(table, "a", 5)
        self.assertEqual(table["a"]["count"], 1)
        self.assertEqual(table["a"]["locked_until"], 0)
        self.assertAlmostEqual(table["a"]["last_try"], time.time(), delta=2)

    def test_tries_under_the_limit_do_not_lock(self):
        table = {}
        for _ in range(4):
            main.count_failure(table, "a", 5)
        self.assertEqual(table["a"]["count"], 4)
        self.assertEqual(table["a"]["locked_until"], 0)

    def test_the_try_at_the_limit_locks_and_restarts_the_count(self):
        table = {}
        for _ in range(5):
            main.count_failure(table, "a", 5)
        self.assertEqual(table["a"]["count"], 0)
        self.assertAlmostEqual(table["a"]["locked_until"],
                               time.time() + main.LOGIN_LOCK_MINUTES * 60, delta=2)

    def test_a_limit_of_one_locks_on_the_first_try(self):
        table = {}
        main.count_failure(table, "a", 1)
        self.assertGreater(table["a"]["locked_until"], time.time())

    def test_every_key_has_its_own_count(self):
        table = {}
        for _ in range(3):
            main.count_failure(table, "a", 5)
        main.count_failure(table, "b", 5)
        self.assertEqual((table["a"]["count"], table["b"]["count"]), (3, 1))


class ForgettingOldFailures(unittest.TestCase):
    """forget_old_failures(): drops computers that have been quiet for 15 minutes."""

    def setUp(self):
        main.FAILED_LOGINS.clear()
        main.FAILED_BY_IP.clear()
        self.addCleanup(main.FAILED_LOGINS.clear)
        self.addCleanup(main.FAILED_BY_IP.clear)

    def entry(self, minutes_ago):
        return {"count": 2, "locked_until": 0, "last_try": time.time() - minutes_ago * 60}

    def test_nothing_to_forget_is_fine(self):
        main.forget_old_failures()
        self.assertEqual((main.FAILED_LOGINS, main.FAILED_BY_IP), ({}, {}))

    def test_an_entry_quiet_for_16_minutes_is_forgotten_from_both_tables(self):
        main.FAILED_LOGINS[("1.1.1.1", "a@x.com")] = self.entry(16)
        main.FAILED_BY_IP["1.1.1.1"] = self.entry(16)
        main.forget_old_failures()
        self.assertEqual((main.FAILED_LOGINS, main.FAILED_BY_IP), ({}, {}))

    def test_an_entry_quiet_for_14_minutes_is_kept(self):
        main.FAILED_BY_IP["1.1.1.1"] = self.entry(14)
        main.forget_old_failures()
        self.assertIn("1.1.1.1", main.FAILED_BY_IP)

    def test_only_the_old_entries_go(self):
        main.FAILED_BY_IP["old"] = self.entry(30)
        main.FAILED_BY_IP["recent"] = self.entry(1)
        main.forget_old_failures()
        self.assertEqual(list(main.FAILED_BY_IP), ["recent"])


# =============================================================================
# 2.1  Unit tests: comparing two saved maps (database/import_run.py)
# =============================================================================

class ClassifyingCells(unittest.TestCase):
    """classify_cells(values): below -0.4 is FREE, above 1.2 is SOLID, else NOT_SEEN."""

    def classify(self, *values):
        return list(import_run.classify_cells(array.array("d", values)))

    def test_one_value_from_each_class(self):
        self.assertEqual(self.classify(-1.0, 0.0, 2.0),
                         [import_run.FREE, import_run.NOT_SEEN, import_run.SOLID])

    def test_the_free_edge(self):
        self.assertEqual(self.classify(-0.41, -0.4),
                         [import_run.FREE, import_run.NOT_SEEN])

    def test_the_solid_edge(self):
        self.assertEqual(self.classify(1.2, 1.21),
                         [import_run.NOT_SEEN, import_run.SOLID])

    def test_an_empty_layer_gives_nothing(self):
        self.assertEqual(import_run.classify_cells(array.array("d")), bytearray())


class MapsLineUp(unittest.TestCase):
    """maps_line_up((res, x, y), (res, x, y)): same resolution, origins within 0.25 of a cell."""

    BASE = (0.05, -10.0, -7.5)

    def test_the_same_frame_lines_up(self):
        self.assertTrue(import_run.maps_line_up(self.BASE, self.BASE))

    def test_a_different_resolution_does_not(self):
        self.assertFalse(import_run.maps_line_up(self.BASE, (0.1, -10.0, -7.5)))

    def test_an_origin_a_little_off_in_x_still_lines_up(self):
        self.assertTrue(import_run.maps_line_up(self.BASE, (0.05, -10.01, -7.5)))

    def test_an_origin_too_far_off_in_x_does_not(self):
        self.assertFalse(import_run.maps_line_up(self.BASE, (0.05, -10.1, -7.5)))

    def test_an_origin_too_far_off_in_y_does_not(self):
        self.assertFalse(import_run.maps_line_up(self.BASE, (0.05, -10.0, -7.4)))


class Regions(unittest.TestCase):
    """clusters(cells): touching cells (sideways or corner to corner) become one region."""

    def sizes(self, cells):
        return sorted(len(region) for region in import_run.clusters(cells))

    def test_no_cells_no_regions(self):
        self.assertEqual(import_run.clusters(set()), [])

    def test_one_cell_is_one_region(self):
        self.assertEqual(self.sizes({(4, 4)}), [1])

    def test_cells_side_by_side_are_one_region(self):
        self.assertEqual(self.sizes({(0, 0), (0, 1)}), [2])

    def test_cells_corner_to_corner_are_one_region(self):
        self.assertEqual(self.sizes({(0, 0), (1, 1)}), [2])

    def test_a_gap_makes_two_regions(self):
        self.assertEqual(self.sizes({(0, 0), (0, 1), (0, 3)}), [1, 2])

    def test_the_cells_passed_in_are_left_alone(self):
        cells = {(0, 0), (0, 1)}
        import_run.clusters(cells)
        self.assertEqual(cells, {(0, 0), (0, 1)})


class RegionCore(unittest.TestCase):
    """has_core(region): true if some cell has all 8 neighbours in the region (a 3 x 3 somewhere)."""

    def test_a_3_by_3_block_has_a_core(self):
        self.assertTrue(import_run.has_core([(r, c) for r in range(3) for c in range(3)]))

    def test_a_block_bigger_than_3_by_3_has_a_core(self):
        self.assertTrue(import_run.has_core([(r, c) for r in range(4) for c in range(6)]))

    def test_a_thin_line_has_none(self):
        self.assertFalse(import_run.has_core([(0, c) for c in range(20)]))

    def test_a_plus_shape_has_none(self):
        self.assertFalse(import_run.has_core([(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]))

    def test_no_cells_have_none(self):
        self.assertFalse(import_run.has_core([]))


class FindingChanges(unittest.TestCase):
    """find_changes(old_grid, new_grid): the whole comparison, two saved grids in, changes out."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.base = solid_layer()

    def grid(self, name, cells, **frame):
        write_grid(self.folder / name, cells, **frame)
        return self.folder / name / "grid.npz"

    def test_the_same_map_has_no_changes(self):
        old, new = self.grid("old", self.base), self.grid("new", self.base)
        self.assertEqual(import_run.find_changes(old, new), [])

    def test_a_new_box_appeared(self):
        old = self.grid("old", self.base)
        new = self.grid("new", with_block(self.base, range(15, 19), range(25, 29)))
        (change,) = import_run.find_changes(old, new)
        self.assertEqual(change["change_type"], "appeared")
        self.assertEqual(change["cells"], 16)
        self.assertAlmostEqual(change["width"], 0.2)
        self.assertAlmostEqual(change["height"], 0.2)

    def test_a_box_that_is_gone_disappeared(self):
        box = with_block(self.base, range(15, 19), range(25, 29))
        old, new = self.grid("old", box), self.grid("new", self.base)
        (change,) = import_run.find_changes(old, new)
        self.assertEqual(change["change_type"], "disappeared")

    def test_maps_that_do_not_line_up_give_none(self):
        old = self.grid("old", self.base)
        new = self.grid("new", self.base, origin=(-9.0, -7.5))
        self.assertIsNone(import_run.find_changes(old, new))

    def test_a_missing_file_is_an_error(self):
        old = self.grid("old", self.base)
        with self.assertRaises(OSError):
            import_run.find_changes(old, self.folder / "nowhere" / "grid.npz")


# =============================================================================
# 2.2  Independent path testing: login() in main.py
#
# Flow graph (see the report):  V(G) = 6 independent paths
#
#   P1  no wrong tries on record, right password          -> 200
#   P2  a wrong try on record but not locked, right pw    -> 200
#   P3  this computer + this email is locked              -> 429
#   P4  this computer is locked (any email)               -> 429
#   P5  email that has no account                         -> 401
#   P6  email with an account, wrong password             -> 401
# =============================================================================

class LoginPaths(AppTest):
    WRONG_EMAIL_OR_PASSWORD = "Email or password is wrong"

    def test_p1_clean_record_and_right_password_logs_in(self):
        response = login(self.client, **DEMO)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["first_name"], "Demo")
        self.assertIn(main.SESSION_COOKIE, response.cookies)
        self.assertEqual(main.FAILED_LOGINS, {})

    def test_p2_a_wrong_try_that_has_not_locked_does_not_stop_the_right_password(self):
        login(self.client, DEMO["email"], "wrong")
        self.assertEqual(main.FAILED_LOGINS[("testclient", DEMO["email"])]["count"], 1)
        response = login(self.client, **DEMO)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(("testclient", DEMO["email"]), main.FAILED_LOGINS)

    def test_p3_a_locked_email_is_refused_even_with_the_right_password(self):
        for _ in range(main.MAX_LOGIN_FAILURES):
            login(self.client, DEMO["email"], "wrong")
        response = login(self.client, **DEMO)
        self.assertEqual(response.status_code, 429)
        self.assertIn("Too many wrong tries", response.json()["detail"])

    def test_p4_a_locked_computer_is_refused_for_an_email_that_was_not_locked(self):
        for number in range(main.MAX_IP_FAILURES):
            login(self.client, f"nobody{number}@example.com", "wrong")
        self.assertNotIn(("testclient", DEMO["email"]), main.FAILED_LOGINS)
        response = login(self.client, **DEMO)
        self.assertEqual(response.status_code, 429)

    def test_p5_an_email_with_no_account_is_401(self):
        response = login(self.client, "nobody@example.com", "whatever1")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], self.WRONG_EMAIL_OR_PASSWORD)

    def test_p6_a_wrong_password_is_401_with_the_same_message(self):
        response = login(self.client, DEMO["email"], "wrong")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], self.WRONG_EMAIL_OR_PASSWORD)


# =============================================================================
# 3  Validation testing
#
# Requirement 1: only a logged-in user sees data, and only their own.
# Requirement 2: the dashboard shows what changed between a user's scans.
# =============================================================================

class LoginRequirement(AppTest):
    """Requirement 1, one test per equivalence class (EC) in the report."""

    def test_ec1_right_email_and_password(self):
        self.assertEqual(login(self.client, **DEMO).status_code, 200)
        self.assertEqual(self.client.get("/api/me").json()["email"], DEMO["email"])

    def test_ec2_right_email_wrong_password(self):
        self.assertEqual(login(self.client, DEMO["email"], "nope").status_code, 401)
        self.assertEqual(self.client.get("/api/me").status_code, 401)

    def test_ec3_email_with_no_account(self):
        self.assertEqual(login(self.client, "nobody@example.com", "demo1234").status_code, 401)

    def test_ec4_email_typed_with_capitals_and_spaces(self):
        self.assertEqual(login(self.client, "  DEMO@Example.COM ", DEMO["password"]).status_code, 200)

    def test_ec5_empty_email_and_password(self):
        # the login page stops this before it is sent; the server refuses it too
        self.assertEqual(login(self.client, "", "").status_code, 401)

    def test_ec6_five_wrong_tries_lock_the_account_for_that_computer(self):
        for _ in range(5):
            login(self.client, DEMO["email"], "nope")
        self.assertEqual(login(self.client, **DEMO).status_code, 429)

    def test_ec7_nobody_logged_in_gets_no_data(self):
        for path in ("/api/drones", "/api/sessions", "/api/me"):
            self.assertEqual(self.client.get(path).status_code, 401, path)
        self.assertEqual(self.client.get("/dashboard", follow_redirects=False).status_code, 307)

    def test_ec8_a_user_sees_only_their_own_drones(self):
        self.login_demo()
        self.assertGreater(len(self.client.get("/api/drones").json()), 0)
        self.client.post("/api/logout")
        register(self.client, "newbie@example.com")
        login(self.client, "newbie@example.com", "violet tangerine harbor")
        self.assertEqual(self.client.get("/api/drones").json(), [])
        self.assertEqual(self.client.get("/api/sessions").json(), [])


class ChangesRequirement(AppTest):
    """Requirement 2, one test per equivalence class (EC) in the report."""

    def setUp(self):
        super().setUp()
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.memory = self.folder / "memory"
        self.saved = self.folder / "saved_runs"
        self.base = solid_layer()
        self.conn = db.connect()
        self.addCleanup(self.conn.close)
        self.demo_id = self.conn.execute(
            "SELECT user_id FROM User WHERE email = ?", (DEMO["email"],)).fetchone()["user_id"]
        self.login_demo()

    def scan(self, cells, **frame):
        """Saves a finished run whose map is `cells`; returns the dashboard's row for it."""
        write_grid(self.memory, cells, **frame)
        session_id = import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                                           conn=self.conn, saved_dir=self.saved)
        self.conn.commit()
        rows = self.client.get("/api/sessions").json()
        return next(row for row in rows if row["session_id"] == session_id)

    def changes(self, row):
        return self.client.get(f"/api/sessions/{row['session_id']}/changes").json()

    def test_ec1_the_first_scan_is_the_baseline(self):
        first = self.scan(self.base)
        self.assertIsNone(first["compared_with"])
        self.assertEqual(self.changes(first), [])

    def test_ec2_the_same_place_twice_shows_no_changes(self):
        self.scan(self.base)
        second = self.scan(self.base)
        self.assertTrue(second["compared_ok"])
        self.assertEqual(second["change_count"], 0)

    def test_ec3_something_that_appeared(self):
        self.scan(self.base)
        second = self.scan(with_block(self.base, range(15, 19), range(25, 29)))
        (change,) = self.changes(second)
        self.assertEqual(change["change_type"], "appeared")
        self.assertEqual(change["description"], "Something appeared here, about 0.2 x 0.2 m")

    def test_ec4_something_that_disappeared(self):
        self.scan(with_block(self.base, range(15, 19), range(25, 29)))
        second = self.scan(self.base)
        (change,) = self.changes(second)
        self.assertEqual(change["change_type"], "disappeared")

    def test_ec5_the_smallest_change_that_counts_is_12_cells(self):
        self.scan(self.base)
        eleven = with_block(self.base, range(15, 18), range(25, 28))         # 3 x 3 = 9 cells
        eleven = with_block(eleven, [15], [28, 29])                          # + 2 = 11 cells
        self.assertEqual(self.scan(eleven)["change_count"], 0)
        self.scan(self.base)                                                 # back to the plain map
        twelve = with_block(self.base, range(15, 18), range(25, 29))         # 3 x 4 = 12 cells
        self.assertEqual(self.scan(twelve)["change_count"], 1)

    def test_ec6_a_thin_line_is_not_a_change(self):
        self.scan(self.base)
        line = with_block(self.base, [20], range(20, 40))                    # 1 x 20 cells
        self.assertEqual(self.scan(line)["change_count"], 0)

    def test_ec7_maps_that_started_somewhere_else_cannot_be_compared(self):
        self.scan(self.base)
        second = self.scan(with_block(self.base, range(15, 19), range(25, 29)), origin=(-9.0, -7.5))
        self.assertFalse(second["compared_ok"])
        self.assertEqual(self.changes(second), [])

    def test_ec8_another_users_scans_are_not_compared_with_mine(self):
        self.scan(self.base)
        register(self.client, "newbie@example.com")
        other_id = self.conn.execute(
            "SELECT user_id FROM User WHERE email = 'newbie@example.com'").fetchone()["user_id"]
        write_grid(self.memory, with_block(self.base, range(15, 19), range(25, 29)))
        session_id = import_run.import_run(other_id, self.memory, db.now(), db.now(),
                                           conn=self.conn, saved_dir=self.saved)
        self.conn.commit()
        count = self.conn.execute(
            "SELECT COUNT(*) AS n FROM ChangeRecord WHERE current_session_id = ?",
            (session_id,)).fetchone()["n"]
        self.assertEqual(count, 0)          # their first scan is their own baseline


if __name__ == "__main__":
    unittest.main()
