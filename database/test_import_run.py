"""Checks for import_run.py: saving a finished run into the database.

    python test_import_run.py

Each test builds a fresh temporary database and a fake run folder, so nothing
here touches delta.db or the simulation.
"""

import os
import math
import shutil
import sqlite3
import struct
import tempfile
import time
import unittest
import zipfile
import zlib
from pathlib import Path

import db
import import_run
import seed

# The fake map: 40 rows x 50 columns, 5 cm a cell, with an origin of (-10, -7.5).
# Rows 10..29 and columns 15..44 were explored: free floor, with a wall along
# the top row (29, the highest y) and along the left column (15).
ROWS, COLUMNS = 40, 50
FIRST_ROW, LAST_ROW, FIRST_COLUMN, LAST_COLUMN = 10, 29, 15, 44


def npy(values, shape=None, descr="<f8"):
    """The bytes of an .npy file holding floats (little-endian), like numpy writes them."""
    shape = shape if shape is not None else ((len(values),) if len(values) > 1 else ())
    shape_text = "()" if shape == () else "(" + ", ".join(str(n) for n in shape) + ("," if len(shape) == 1 else "") + ")"
    text = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}"
    padding = (64 - (10 + len(text) + 1) % 64) % 64      # numpy pads its header to 64 bytes
    header = (text + " " * padding + "\n").encode("latin1")
    code = "d" if descr == "<f8" else "f"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header \
        + struct.pack(f"<{len(values)}{code}", *values)


def solid_layer():
    """The fake map's solid layer, row by row: 0 not seen, -1 free, 2 solid."""
    cells = [0.0] * (ROWS * COLUMNS)
    for row in range(FIRST_ROW, LAST_ROW + 1):
        for column in range(FIRST_COLUMN, LAST_COLUMN + 1):
            cells[row * COLUMNS + column] = -1.0
    for column in range(FIRST_COLUMN, LAST_COLUMN + 1):
        cells[LAST_ROW * COLUMNS + column] = 2.0
    for row in range(FIRST_ROW, LAST_ROW + 1):
        cells[row * COLUMNS + FIRST_COLUMN] = 2.0
    return cells


def fake_memory_folder(folder, replica=True, layer="explored"):
    """What a DELTA run leaves behind. `layer`: "explored", "empty" (nothing seen) or None (no layer)."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "grid.npz", "w") as archive:
        archive.writestr("resolution.npy", npy([0.05]))
        archive.writestr("origin.npy", npy([-10.0, -7.5]))
        if layer == "explored":
            archive.writestr("solid_layer.npy", npy(solid_layer(), (ROWS, COLUMNS), "<f4"))
        elif layer == "empty":
            archive.writestr("solid_layer.npy", npy([0.0] * (ROWS * COLUMNS), (ROWS, COLUMNS), "<f4"))
    if replica:
        (folder / "replica.ply").write_text("ply\nend_header\n")
    (folder / "meta.json").write_text('{"scene": "demo"}')


def decode_png(data):
    """Width, height and a pixel(x, y) -> (r, g, b) for the PNGs import_run draws (8-bit RGB, no filtering)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    position, packed = 8, b""
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        if kind == b"IDAT":
            packed += data[position + 8:position + 8 + length]
        position += 12 + length
    raw = zlib.decompress(packed)
    stride = 1 + width * 3
    rows = [raw[i * stride + 1:(i + 1) * stride] for i in range(height)]
    return width, height, lambda x, y: tuple(rows[y][x * 3:x * 3 + 3])


class SavingARun(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.conn = db.init_db(self.folder / "test.db")
        seed.seed(self.conn)
        self.memory = self.folder / "memory"
        self.saved = self.folder / "saved_runs"
        self.started = db.now()
        fake_memory_folder(self.memory)
        self.demo_id = self.conn.execute(
            "SELECT user_id FROM User WHERE email = 'demo@example.com'").fetchone()["user_id"]

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def save(self, user_id=None, memory=None):
        return import_run.import_run(
            user_id or self.demo_id, memory or self.memory,
            self.started, db.now(), conn=self.conn, saved_dir=self.saved)

    def count(self, table):
        return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def names(self, session_id):
        return [r["filename"] for r in self.conn.execute(
            "SELECT filename FROM File WHERE session_id = ? ORDER BY filename", (session_id,))]

    def test_reads_resolution_and_origin_without_numpy(self):
        grid = self.memory / "grid.npz"
        self.assertEqual(import_run.read_floats(grid, "resolution"), [0.05])
        self.assertEqual(import_run.read_floats(grid, "origin"), [-10.0, -7.5])

    def test_reads_a_whole_grid_without_numpy(self):
        values, shape = import_run.read_array(self.memory / "grid.npz", "solid_layer")
        self.assertEqual(shape, (ROWS, COLUMNS))
        self.assertEqual(list(values), solid_layer())

    def test_saves_a_session_three_files_and_a_map(self):
        before = self.count("Session")
        session_id = self.save()
        self.assertEqual(self.count("Session"), before + 1)

        session = self.conn.execute("SELECT * FROM Session WHERE session_id = ?", (session_id,)).fetchone()
        drone = self.conn.execute("SELECT * FROM Drone WHERE drone_id = ?", (session["drone_id"],)).fetchone()
        self.assertEqual(drone["serial_number"], "DELTA-SIM-0001")   # the demo user's own drone
        self.assertEqual(session["started_at"], self.started)

        files = self.conn.execute(
            "SELECT * FROM File WHERE session_id = ? ORDER BY filename", (session_id,)).fetchall()
        self.assertEqual([f["filename"] for f in files], ["grid.npz", "map.png", "replica.ply"])
        for f in files:
            self.assertEqual(f["file_type"], "map_export")
            self.assertEqual(f["owner_id"], self.demo_id)
            self.assertTrue((self.saved / f"session-{session_id}" / f["filename"]).is_file())
            self.assertEqual(f["storage_url"], f"saved_runs/session-{session_id}/{f['filename']}")
        self.assertEqual(files[1]["mime_type"], "image/png")

        record = self.conn.execute("SELECT * FROM MapRecord WHERE session_id = ?", (session_id,)).fetchone()
        self.assertEqual((record["resolution"], record["origin_x"], record["origin_y"]), (0.05, -10.0, -7.5))
        self.assertEqual(record["file_id"], files[0]["file_id"])      # the map file, not the picture

    def test_the_picture_shows_what_was_seen(self):
        session_id = self.save()
        width, height, pixel = decode_png((self.saved / f"session-{session_id}" / "map.png").read_bytes())

        # explored part: 20 rows x 30 columns, plus 10 cells of margin where the grid has room
        # (rows 0..39 = 40, columns 5..49 = 45), zoomed 700 // 45 = 15 times
        self.assertEqual((width, height), (45 * 15, 40 * 15))

        grey, white, dark = (0xD9, 0xDB, 0xE0), (0xFF, 0xFF, 0xFF), (0x1F, 0x29, 0x37)
        self.assertEqual(pixel(5, 5), grey)                       # corner: never seen
        self.assertEqual(pixel(375, 285), white)                  # row 20, column 30: free floor
        self.assertEqual(pixel(230, 155), dark)                   # row 29, column 20: the wall
        # up is +y: the wall (row 29, the highest y) is drawn ABOVE the floor (row 20)
        self.assertLess(155, 285)

    def test_the_saved_copy_survives_the_run_folder_being_wiped(self):
        session_id = self.save()
        shutil.rmtree(self.memory)               # the next run in that slot starts fresh
        self.assertTrue((self.saved / f"session-{session_id}" / "grid.npz").is_file())

    def test_a_user_with_no_drone_gets_a_simulated_one(self):
        self.assertEqual(self.conn.execute(
            "INSERT INTO User (username, email, password_hash) VALUES ('new', 'new@example.com', 'x')"
        ).rowcount, 1)
        new_id = self.conn.execute("SELECT user_id FROM User WHERE username = 'new'").fetchone()["user_id"]
        session_id = self.save(user_id=new_id)
        drone = self.conn.execute(
            "SELECT d.* FROM Drone d JOIN Session s ON s.drone_id = d.drone_id WHERE s.session_id = ?",
            (session_id,)).fetchone()
        self.assertEqual(drone["owner_id"], new_id)
        self.assertEqual(drone["status"], "active")
        self.assertEqual(drone["serial_number"], f"DELTA-SIM-U{new_id:04d}")

    def test_the_replica_is_optional(self):
        shutil.rmtree(self.memory)
        fake_memory_folder(self.memory, replica=False)
        self.assertEqual(self.names(self.save()), ["grid.npz", "map.png"])

    def test_a_map_that_cannot_be_drawn_is_still_saved(self):
        shutil.rmtree(self.memory)
        fake_memory_folder(self.memory, layer=None)      # no solid layer to draw
        session_id = self.save()
        self.assertEqual(self.names(session_id), ["grid.npz", "replica.ply"])
        self.assertEqual(self.count("MapRecord"), 3)     # the 2 demo scans, plus this one

    def test_a_map_where_nothing_was_seen_has_no_picture(self):
        shutil.rmtree(self.memory)
        fake_memory_folder(self.memory, layer="empty")
        self.assertEqual(self.names(self.save()), ["grid.npz", "replica.ply"])

    def test_a_run_with_no_map_saves_nothing(self):
        (self.memory / "grid.npz").unlink()
        before = self.count("Session")
        self.assertIsNone(self.save())
        self.assertEqual(self.count("Session"), before)

    def test_a_map_left_by_an_earlier_run_is_not_saved(self):
        long_ago = time.time() - 3600
        os.utime(self.memory / "grid.npz", (long_ago, long_ago))
        before = self.count("Session")
        self.assertIsNone(self.save())
        self.assertEqual(self.count("Session"), before)

    # What a real DELTA run leaves: memory/<scene>/<pose source>/ with the map in it,
    # and (because the website starts runs with --fresh) the run before in <pose>.previous.

    def real_layout(self, scene="102816036"):
        self.memory.mkdir(parents=True, exist_ok=True)
        (self.memory / ".in-use").write_text("")         # DELTA leaves this empty marker too
        return self.memory / scene / "rtabmap"

    def test_a_map_in_the_scene_and_pose_folders_is_found(self):
        shutil.rmtree(self.memory)
        fake_memory_folder(self.real_layout())
        session_id = self.save()
        self.assertEqual(self.names(session_id), ["grid.npz", "map.png", "replica.ply"])
        record = self.conn.execute("SELECT * FROM MapRecord WHERE session_id = ?", (session_id,)).fetchone()
        self.assertEqual((record["resolution"], record["origin_x"]), (0.05, -10.0))

    def test_the_previous_runs_map_is_never_saved(self):
        shutil.rmtree(self.memory)
        fake_memory_folder(self.real_layout(), replica=False)                # this run: no replica
        previous = self.memory / "102816036" / "rtabmap.previous"
        fake_memory_folder(previous, replica=True)                           # the run before: has one
        future = time.time() + 100                                           # and looks NEWER
        os.utime(previous / "grid.npz", (future, future))
        self.assertEqual(self.names(self.save()), ["grid.npz", "map.png"])   # so it was not the one used

    def test_only_a_previous_map_means_nothing_to_save(self):
        shutil.rmtree(self.memory)
        fake_memory_folder(self.real_layout().with_name("rtabmap.previous"))
        before = self.count("Session")
        self.assertIsNone(self.save())
        self.assertEqual(self.count("Session"), before)

    def test_the_newest_of_several_scenes_is_used(self):
        shutil.rmtree(self.memory)
        old = self.real_layout("111")
        fake_memory_folder(old, replica=True)
        long_ago = time.time() - 3600
        os.utime(old / "grid.npz", (long_ago, long_ago))
        fake_memory_folder(self.real_layout("222"), replica=False)
        self.assertEqual(self.names(self.save()), ["grid.npz", "map.png"])

    def test_an_old_map_in_the_real_layout_is_not_saved(self):
        shutil.rmtree(self.memory)
        folder = self.real_layout()
        fake_memory_folder(folder)
        long_ago = time.time() - 3600
        os.utime(folder / "grid.npz", (long_ago, long_ago))
        self.assertIsNone(self.save())

    def test_a_memory_folder_that_does_not_exist_saves_nothing(self):
        shutil.rmtree(self.memory)
        self.assertIsNone(self.save())

    def test_a_database_error_saves_nothing(self):
        before = (self.count("Session"), self.count("Drone"), self.count("File"))
        with self.assertRaises(sqlite3.IntegrityError):
            self.save(user_id=9999)              # no such user
        self.assertEqual((self.count("Session"), self.count("Drone"), self.count("File")), before)
        self.assertFalse(self.saved.exists() and any(self.saved.iterdir()))


def write_grid(folder, cells, origin=(-10.0, -7.5), resolution=0.05, shape=(ROWS, COLUMNS)):
    """A grid.npz with the given solid layer (flat list, row by row) and map frame."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "grid.npz", "w") as archive:
        archive.writestr("resolution.npy", npy([resolution]))
        archive.writestr("origin.npy", npy(list(origin)))
        archive.writestr("solid_layer.npy", npy(cells, shape, "<f4"))


def with_block(cells, rows, columns, value=2.0):
    """A copy of a layer with a rectangle set to `value` (2.0 solid, -1.0 free, 0.0 not seen)."""
    cells = list(cells)
    for row in rows:
        for column in columns:
            cells[row * COLUMNS + column] = value
    return cells


class ComparingMaps(unittest.TestCase):
    """The changes between a run's map and the same user's previous saved map."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.conn = db.init_db(self.folder / "test.db")
        seed.seed(self.conn)
        self.memory = self.folder / "memory"
        self.saved = self.folder / "saved_runs"
        self.demo_id = self.conn.execute(
            "SELECT user_id FROM User WHERE email = 'demo@example.com'").fetchone()["user_id"]
        self.base = solid_layer()

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def save(self, cells, user_id=None, **frame):
        """Saves a run whose map is `cells` and returns its session_id."""
        write_grid(self.memory, cells, **frame)
        return import_run.import_run(user_id or self.demo_id, self.memory, db.now(), db.now(),
                                     conn=self.conn, saved_dir=self.saved)

    def changes(self, session_id):
        return self.conn.execute(
            "SELECT * FROM ChangeRecord WHERE current_session_id = ? ORDER BY change_id",
            (session_id,)).fetchall()

    def test_the_first_scan_is_the_baseline_and_has_no_changes(self):
        first = self.save(self.base)
        self.assertEqual(self.changes(first), [])

    def test_the_same_map_twice_has_no_changes(self):
        self.save(self.base)
        self.assertEqual(self.changes(self.save(self.base)), [])

    def test_something_that_appeared_is_a_change_with_its_world_position(self):
        first = self.save(self.base)
        box = with_block(self.base, range(15, 19), range(25, 29))        # 4 x 4 cells of solid
        second = self.save(box)

        (change,) = self.changes(second)
        self.assertEqual(change["change_type"], "appeared")
        self.assertIsNone(change["object_id"])
        self.assertEqual((change["previous_session_id"], change["current_session_id"]), (first, second))
        # columns 25..28 and rows 15..18 are centred on (26.5, 16.5) cells
        self.assertAlmostEqual(change["x"], -10.0 + 27.0 * 0.05)
        self.assertAlmostEqual(change["y"], -7.5 + 17.0 * 0.05)
        self.assertIsNone(change["z"])
        self.assertEqual(change["description"], "Something appeared here, about 0.2 x 0.2 m")

    def test_something_that_disappeared_is_a_change(self):
        box = with_block(self.base, range(15, 19), range(25, 29))
        self.save(box)
        (change,) = self.changes(self.save(self.base))
        self.assertEqual(change["change_type"], "disappeared")
        self.assertEqual(change["description"], "Something is gone from here, about 0.2 x 0.2 m")

    def test_the_size_is_measured_along_x_and_along_y(self):
        self.save(self.base)
        wide = with_block(self.base, range(15, 19), range(20, 32))       # 4 rows high, 12 columns wide
        (change,) = self.changes(self.save(wide))
        self.assertEqual(change["description"], "Something appeared here, about 0.6 x 0.2 m")

    def test_specks_and_thin_lines_are_not_changes(self):
        self.save(self.base)
        speck = with_block(self.base, range(15, 17), range(25, 27))      # 4 cells
        line = with_block(speck, range(20, 21), range(18, 40))           # 1 cell thick, 22 long
        self.assertEqual(self.changes(self.save(line)), [])

    def test_the_smallest_thing_that_counts_is_twelve_cells(self):
        self.save(self.base)
        eleven = with_block(self.base, range(15, 18), range(25, 29))
        eleven[15 * COLUMNS + 28] = -1.0                                  # take one cell out of 3 x 4
        self.assertEqual(self.changes(self.save(eleven)), [])
        self.save(self.base)                                              # back to the plain map
        twelve = with_block(self.base, range(15, 18), range(25, 29))      # 3 x 4
        self.assertEqual(len(self.changes(self.save(twelve))), 1)

    def test_cells_the_earlier_scan_never_saw_are_not_compared(self):
        self.save(self.base)
        new_room = with_block(self.base, range(2, 8), range(2, 8))        # rows 2..7 were not seen before
        self.assertEqual(self.changes(self.save(new_room)), [])

    def test_two_changes_are_listed_biggest_first(self):
        self.save(self.base)
        two = with_block(self.base, range(12, 16), range(20, 24))         # 16 cells
        two = with_block(two, range(20, 26), range(30, 36))               # 36 cells
        changes = self.changes(self.save(two))
        self.assertEqual(len(changes), 2)
        self.assertIn("0.3 x 0.3", changes[0]["description"])             # the 6 x 6 one first
        self.assertIn("0.2 x 0.2", changes[1]["description"])

    def test_a_long_list_is_cut_to_the_biggest(self):
        self.save(self.base)
        three = with_block(self.base, range(12, 16), range(20, 24))
        three = with_block(three, range(20, 26), range(30, 36))
        three = with_block(three, range(12, 15), range(36, 40))
        old = import_run.MAX_CHANGES
        import_run.MAX_CHANGES = 2
        try:
            self.assertEqual(len(self.changes(self.save(three))), 2)
        finally:
            import_run.MAX_CHANGES = old

    def test_a_scan_is_compared_with_the_one_just_before_it(self):
        self.save(self.base)
        box = with_block(self.base, range(15, 19), range(25, 29))
        second = self.save(box)
        third = self.save(box)                                            # nothing new since the second
        self.assertEqual(self.changes(third), [])
        self.assertEqual(len(self.changes(second)), 1)

    def test_maps_from_a_different_start_are_not_compared(self):
        self.save(self.base)
        box = with_block(self.base, range(15, 19), range(25, 29))
        shifted = self.save(box, origin=(-9.0, -7.5))                     # started a metre over
        self.assertIsNotNone(shifted)                                     # the scan is still saved
        self.assertEqual(self.changes(shifted), [])

    def test_a_start_a_little_off_is_still_compared(self):
        self.save(self.base)
        box = with_block(self.base, range(15, 19), range(25, 29))
        self.assertEqual(len(self.changes(self.save(box, origin=(-10.005, -7.505)))), 1)

    def test_maps_of_a_different_size_or_resolution_are_not_compared(self):
        self.save(self.base)
        box = with_block(self.base, range(15, 19), range(25, 29))
        self.assertEqual(self.changes(self.save(box, resolution=0.1)), [])
        other = self.save([-1.0] * (20 * 20), shape=(20, 20))
        self.assertEqual(self.changes(other), [])

    def test_a_scan_with_a_broken_earlier_map_is_still_saved(self):
        first = self.save(self.base)
        (self.saved / f"session-{first}" / "grid.npz").write_bytes(b"not a zip")
        second = self.save(with_block(self.base, range(15, 19), range(25, 29)))
        self.assertIsNotNone(second)
        self.assertEqual(self.changes(second), [])

    def test_another_users_scans_are_never_compared(self):
        self.save(self.base)
        other = self.conn.execute(
            "INSERT INTO User (username, email, password_hash) VALUES ('b', 'b@example.com', 'x')").lastrowid
        self.conn.commit()
        box = with_block(self.base, range(15, 19), range(25, 29))
        self.assertEqual(self.changes(self.save(box, user_id=other)), [])

    def test_the_seed_scans_without_a_map_file_do_not_count(self):
        self.assertEqual(self.changes(self.save(self.base)), [])         # the demo user has seed scans already

    def forget_the_changes(self):
        """Back to how scans saved before comparing existed look: no changes at all."""
        self.conn.execute("DELETE FROM ChangeRecord WHERE object_id IS NULL")
        self.conn.commit()

    def compare_all(self, **options):
        return import_run.compare_saved_scans(conn=self.conn, saved_dir=self.saved, **options)

    def test_older_scans_can_be_compared_afterwards(self):
        box = with_block(self.base, range(15, 19), range(25, 29))
        first, second, third = self.save(self.base), self.save(box), self.save(self.base)
        self.forget_the_changes()

        self.assertEqual(self.compare_all(), (2, 2))               # scans 2 and 3; the first is the baseline
        (appeared,), (gone,) = self.changes(second), self.changes(third)
        self.assertEqual((appeared["change_type"], appeared["previous_session_id"]), ("appeared", first))
        self.assertEqual((gone["change_type"], gone["previous_session_id"]), ("disappeared", second))
        self.assertEqual(self.changes(first), [])

    def test_comparing_again_does_not_add_the_same_changes_twice(self):
        self.save(self.base)
        self.save(with_block(self.base, range(15, 19), range(25, 29)))
        self.forget_the_changes()
        self.compare_all()
        before = self.conn.execute("SELECT COUNT(*) FROM ChangeRecord").fetchone()[0]
        self.assertEqual(self.compare_all(), (0, 0))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM ChangeRecord").fetchone()[0], before)

    def test_redo_works_the_changes_out_again_and_keeps_the_demo_data(self):
        self.save(self.base)
        second = self.save(with_block(self.base, range(15, 19), range(25, 29)))
        thing = seed._add_object(self.conn, second, "chair", 1.0, 0.0, 1.0, 0.9, db.now(), db.now())
        self.conn.execute(
            "INSERT INTO ChangeRecord (object_id, previous_session_id, current_session_id, change_type, "
            "detected_at) VALUES (?, 1, ?, 'moved', ?)", (thing, second, db.now()))      # a change tied to an object
        self.conn.commit()
        demo = self.conn.execute("SELECT COUNT(*) FROM ChangeRecord WHERE object_id IS NOT NULL").fetchone()[0]
        from_maps = lambda: [c for c in self.changes(second) if c["object_id"] is None]
        old = import_run.MIN_CHANGE_CELLS
        import_run.MIN_CHANGE_CELLS = 100                          # now a 4 x 4 box is too small
        try:
            self.assertEqual(self.compare_all(), (0, 0))           # it already has its change: skipped
            self.assertEqual(len(from_maps()), 1)
            self.assertEqual(self.compare_all(redo=True), (1, 0))
            self.assertEqual(from_maps(), [])
        finally:
            import_run.MIN_CHANGE_CELLS = old
        self.assertEqual(self.compare_all(redo=True), (1, 1))      # and back with the old size
        self.assertEqual(self.conn.execute(
            "SELECT COUNT(*) FROM ChangeRecord WHERE object_id IS NOT NULL").fetchone()[0], demo)

    def test_a_broken_map_does_not_stop_the_backfill(self):
        first = self.save(self.base)
        second = self.save(with_block(self.base, range(15, 19), range(25, 29)))
        third = self.save(with_block(self.base, range(15, 19), range(25, 29)))
        self.forget_the_changes()
        (self.saved / f"session-{first}" / "grid.npz").write_bytes(b"not a zip")
        self.assertEqual(self.compare_all(), (2, 0))               # the 1-2 pair fails, 2-3 has no change
        self.assertEqual((self.changes(second), self.changes(third)), ([], []))

    def test_each_user_is_compared_only_with_their_own_scans(self):
        self.save(self.base)
        other = self.conn.execute(
            "INSERT INTO User (username, email, password_hash) VALUES ('b', 'b@example.com', 'x')").lastrowid
        self.conn.commit()
        theirs = self.save(with_block(self.base, range(15, 19), range(25, 29)), user_id=other)
        self.forget_the_changes()
        self.assertEqual(self.compare_all(), (0, 0))               # each is the first of their own
        self.assertEqual(self.changes(theirs), [])

    def test_scans_from_a_different_start_are_counted_but_get_no_changes(self):
        self.save(self.base)
        shifted = self.save(with_block(self.base, range(15, 19), range(25, 29)), origin=(-3.0, -7.5))
        self.assertEqual(self.compare_all(redo=True), (1, 0))
        self.assertEqual(self.changes(shifted), [])

    def test_cells_that_touch_corner_to_corner_are_one_region(self):
        regions = import_run.clusters({(0, 0), (1, 1), (5, 5)})
        self.assertEqual(sorted(len(r) for r in regions), [1, 2])

    def test_a_region_needs_a_3_by_3_core(self):
        block = [(r, c) for r in range(3) for c in range(3)]
        line = [(0, c) for c in range(20)]
        self.assertTrue(import_run.has_core(block))
        self.assertFalse(import_run.has_core(line))

    def test_maps_line_up_when_the_frame_matches(self):
        self.assertTrue(import_run.maps_line_up((0.05, -10, -7.5), (0.05, -10.01, -7.5)))
        self.assertFalse(import_run.maps_line_up((0.05, -10, -7.5), (0.05, -10.1, -7.5)))
        self.assertFalse(import_run.maps_line_up((0.05, -10, -7.5), (0.1, -10, -7.5)))


# ---------------------------------------------------------------------
# Objects: objects.json saved as ObjectRecord rows, and compared between scans
# ---------------------------------------------------------------------

# A 10 x 10 m room: 100 x 100 cells of 10 cm from (0, 0), all seen free floor,
# with walls round the edge.
ROOM = 100


def room_layer(blocks=()):
    """The room's solid layer; `blocks` are (x0, y0, x1, y1) in metres made solid."""
    cells = [-1.0] * (ROOM * ROOM)
    for i in range(ROOM):
        for row, column in ((0, i), (ROOM - 1, i), (i, 0), (i, ROOM - 1)):
            cells[row * ROOM + column] = 2.0
    for x0, y0, x1, y1 in blocks:
        for row in range(int(y0 * 10), int(y1 * 10)):
            for column in range(int(x0 * 10), int(x1 * 10)):
                cells[row * ROOM + column] = 2.0
    return cells


def write_room(folder, objects, views, blocks=()):
    """A run folder with the room's map and an objects.json."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "grid.npz", "w") as archive:
        archive.writestr("resolution.npy", npy([0.1]))
        archive.writestr("origin.npy", npy([0.0, 0.0]))
        archive.writestr("solid_layer.npy", npy(room_layer(blocks), (ROOM, ROOM), "<f4"))
    import json
    (folder / "objects.json").write_text(json.dumps({
        "objects": [{"label": thing[0], "x": thing[1], "y": thing[2], "z": 0.4, "size": [0.6, 0.9, 0.6],
                     "sightings": 5, "uncertainty": thing[3] if len(thing) > 3 else 0.1}
                    for thing in objects],
        "views": views,
        "camera": {"hfov": 90.0, "max_range": 5.0},
    }))


# Looking round the whole room from its middle: every spot within 5 m is seen.
EVERYWHERE = [[5.0, 5.0, a * 0.785398] for a in range(8)]


class ComparingObjects(unittest.TestCase):
    """What moved, appeared and disappeared, object by object."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.conn = db.init_db(self.folder / "test.db")
        seed.seed(self.conn)
        self.memory = self.folder / "memory"
        self.saved = self.folder / "saved_runs"
        self.demo_id = self.conn.execute(
            "SELECT user_id FROM User WHERE email = 'demo@example.com'").fetchone()["user_id"]

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def save(self, objects, views=EVERYWHERE, blocks=()):
        shutil.rmtree(self.memory, ignore_errors=True)
        write_room(self.memory, objects, views, blocks)
        return import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                                     conn=self.conn, saved_dir=self.saved)

    def changes(self, session_id):
        return [(row["change_type"], row["label"])
                for row in self.conn.execute(
                    "SELECT c.change_type, o.label FROM ChangeRecord c "
                    "LEFT JOIN ObjectRecord o ON o.object_id = c.object_id "
                    "WHERE c.current_session_id = ? ORDER BY c.change_id", (session_id,))]

    def test_each_trusted_object_is_saved_with_its_scan(self):
        session = self.save([("chair", 3.0, 3.0), ("couch", 7.0, 6.0)])
        rows = self.conn.execute("SELECT label, x, y FROM ObjectRecord WHERE session_id = ? "
                                 "ORDER BY object_id", (session,)).fetchall()
        self.assertEqual([(r["label"], r["x"], r["y"]) for r in rows],
                         [("chair", 3.0, 3.0), ("couch", 7.0, 6.0)])
        self.assertTrue((self.saved / f"session-{session}" / "objects.json").is_file())

    def test_nothing_moved_means_no_changes(self):
        self.save([("chair", 3.0, 3.0), ("couch", 7.0, 6.0)])
        second = self.save([("chair", 3.1, 2.9), ("couch", 7.0, 6.2)])
        self.assertEqual(self.changes(second), [])

    def test_a_moved_object_is_one_move_not_a_gone_and_a_new(self):
        self.save([("chair", 3.0, 3.0), ("couch", 7.0, 6.0)])
        second = self.save([("chair", 6.0, 2.0), ("couch", 7.0, 6.0)])
        self.assertEqual(self.changes(second), [("moved", "chair")])
        row = self.conn.execute("SELECT description, x, y FROM ChangeRecord "
                                "WHERE current_session_id = ?", (second,)).fetchone()
        self.assertIn("Moved 3.2 m", row["description"])
        self.assertEqual((row["x"], row["y"]), (6.0, 2.0))

    def test_two_chairs_that_stayed_are_not_taken_for_a_swap(self):
        self.save([("chair", 3.0, 3.0), ("chair", 4.0, 3.0)])
        second = self.save([("chair", 4.05, 3.0), ("chair", 3.0, 3.05)])
        self.assertEqual(self.changes(second), [])

    def test_a_removed_object_that_was_looked_for_disappeared(self):
        first = self.save([("chair", 3.0, 3.0), ("plant", 8.0, 8.0)])
        second = self.save([("chair", 3.0, 3.0)])
        self.assertEqual(self.changes(second), [("disappeared", "plant")])
        tied = self.conn.execute("SELECT o.session_id FROM ChangeRecord c JOIN ObjectRecord o "
                                 "ON o.object_id = c.object_id WHERE c.current_session_id = ?",
                                 (second,)).fetchone()
        self.assertEqual(tied["session_id"], first, "a gone object is tied to the scan it was in")

    def test_a_spot_not_looked_at_this_time_is_not_called_empty(self):
        self.save([("chair", 3.0, 3.0), ("plant", 8.0, 8.0)])
        facing_away = [[5.0, 5.0, 3.93]]           # looking south-west, at the chair only
        second = self.save([("chair", 3.0, 3.0)], views=facing_away)
        self.assertEqual(self.changes(second), [])

    def test_a_spot_behind_a_wall_is_not_called_empty(self):
        wall = [(6.5, 2.0, 6.8, 8.0)]               # between the middle and the plant
        self.save([("chair", 3.0, 3.0), ("plant", 8.0, 5.0)], blocks=wall)
        second = self.save([("chair", 3.0, 3.0)], blocks=wall)
        self.assertEqual(self.changes(second), [])

    def test_a_new_object_where_the_last_scan_looked_appeared(self):
        self.save([("chair", 3.0, 3.0)])
        second = self.save([("chair", 3.0, 3.0), ("trashcan", 6.0, 7.0)])
        self.assertEqual(self.changes(second), [("appeared", "trashcan")])

    def test_a_new_object_where_the_last_scan_never_looked_is_not_new(self):
        self.save([("chair", 3.0, 3.0)], views=[[5.0, 5.0, 3.93]])
        second = self.save([("chair", 3.0, 3.0), ("trashcan", 8.0, 8.0)])
        self.assertEqual(self.changes(second), [])

    def test_a_map_change_where_an_object_moved_is_not_listed_twice(self):
        self.save([("couch", 3.0, 3.0)], blocks=[(2.5, 2.6, 3.5, 3.4)])
        second = self.save([("couch", 7.0, 3.0)], blocks=[(6.5, 2.6, 7.5, 3.4)])
        self.assertEqual(self.changes(second), [("moved", "couch")])

    def test_an_object_scan_is_compared_with_the_last_object_scan(self):
        first = self.save([("chair", 3.0, 3.0)])
        self.assertTrue(import_run.has_object_scan(self.demo_id, conn=self.conn, saved_dir=self.saved))
        (self.memory / "objects.json").unlink()        # a scan driven by hand, no objects
        import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                              conn=self.conn, saved_dir=self.saved)
        third = self.save([("chair", 6.0, 3.0)])
        compared = self.conn.execute("SELECT DISTINCT previous_session_id FROM ChangeRecord "
                                     "WHERE current_session_id = ?", (third,)).fetchall()
        self.assertEqual([row[0] for row in compared], [first])
        self.assertEqual(self.changes(third), [("moved", "chair")])

    def test_no_object_scan_yet_means_the_next_is_the_baseline(self):
        self.assertFalse(import_run.has_object_scan(self.demo_id, conn=self.conn, saved_dir=self.saved))

    def test_the_brains_memory_is_kept_and_put_back_for_the_next_run(self):
        shutil.rmtree(self.memory, ignore_errors=True)
        brain = self.memory / "102816036" / "rtabmap"
        write_room(brain, [("chair", 3.0, 3.0)], EVERYWHERE)
        (brain / "rtabmap.db").write_bytes(b"rtabmap")
        (brain / "meta.json").write_text("{}")
        (brain / "explore.json").write_text('{"looks": [[5, 5]]}')
        (brain / "rtabmap.log").write_text("noise")
        first = import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                                      conn=self.conn, saved_dir=self.saved)
        kept = self.saved / f"session-{first}" / "memory" / "102816036" / "rtabmap"
        self.assertEqual(sorted(p.name for p in kept.iterdir()),
                         ["explore.json", "grid.npz", "meta.json", "objects.json", "rtabmap.db"])

        run = self.folder / "next-run" / "memory"
        (run / "someone-elses").mkdir(parents=True)
        restored = import_run.restore_last_scan(self.demo_id, run, conn=self.conn, saved_dir=self.saved)
        self.assertEqual(restored, first)
        self.assertEqual((run / "102816036" / "rtabmap" / "rtabmap.db").read_bytes(), b"rtabmap")
        self.assertFalse((run / "someone-elses").exists())
        self.assertEqual(import_run.find_map_folder(run), run / "102816036" / "rtabmap")

    def test_nothing_to_put_back_means_a_fresh_start(self):
        self.save([("chair", 3.0, 3.0)])                # no meta.json: no brain memory kept
        run = self.folder / "next-run" / "memory"
        self.assertIsNone(import_run.restore_last_scan(self.demo_id, run, conn=self.conn,
                                                       saved_dir=self.saved))

    # A furnished room, and the same room as a second scan's map puts it:
    # turned 4 degrees and shifted 0.5 m, every object a few cm out besides.
    ROOM_OBJECTS = [("couch", 2.0, 2.0), ("chair", 3.5, 2.2), ("chair", 4.2, 2.2), ("table", 3.8, 3.2),
                    ("tv", 7.5, 2.0), ("plant", 8.0, 7.5), ("bed", 2.5, 7.5), ("shelves", 6.0, 8.2)]

    @staticmethod
    def drifted(objects, turn=4.0, shift=(0.35, -0.35), seed=1):
        import random
        rng = random.Random(seed)
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        out = []
        for label, x, y, *rest in objects:
            dx, dy = x - 5.0, y - 5.0                   # turned about the room's middle
            out.append((label, 5.0 + c * dx - s * dy + shift[0] + rng.uniform(-0.08, 0.08),
                        5.0 + s * dx + c * dy + shift[1] + rng.uniform(-0.08, 0.08), *rest))
        return out

    def test_the_same_room_on_a_slightly_turned_map_has_not_changed(self):
        self.save(self.ROOM_OBJECTS)
        second = self.save(self.drifted(self.ROOM_OBJECTS))
        self.assertEqual(self.changes(second), [])

    def test_one_real_move_is_still_found_on_a_turned_map(self):
        self.save(self.ROOM_OBJECTS)
        moved = [("plant", 6.5, 5.0) if thing[0] == "plant" else thing for thing in self.ROOM_OBJECTS]
        second = self.save(self.drifted(moved))
        self.assertEqual(self.changes(second), [("moved", "plant")])

    def test_drift_in_one_corner_is_not_a_move(self):
        # The map came out 0.6 m off in the north-east corner only
        bent = [(t[0], t[1] + 0.6, t[2] + 0.3) if t[1] > 5.5 and t[2] > 5.5 else t for t in self.ROOM_OBJECTS]
        bent.append(("trashcan", 7.0, 7.0))
        self.save(self.ROOM_OBJECTS + [("trashcan", 6.4, 6.7)])
        second = self.save(bent)
        self.assertEqual(self.changes(second), [])

    def test_a_turned_map_does_not_make_the_walls_appear(self):
        import json
        blocks = [(2.0, 6.0, 3.0, 7.0)]                 # a cupboard (not a labelled object)
        self.save(self.ROOM_OBJECTS, blocks=blocks)
        # The second scan: the same room, its whole map turned 4 degrees and shifted
        straight = room_layer(blocks)
        c, s = math.cos(math.radians(4.0)), math.sin(math.radians(4.0))
        turned = [-1.0] * (ROOM * ROOM)
        for row in range(ROOM):
            for column in range(ROOM):
                x, y = (column + 0.5) * 0.1 - 5.35, (row + 0.5) * 0.1 - 4.65   # undo shift (0.35, -0.35)
                ox, oy = 5.0 + c * x + s * y, 5.0 - s * x + c * y              # undo the turn
                r, k = int(oy // 0.1), int(ox // 0.1)
                turned[row * ROOM + column] = straight[r * ROOM + k] if 0 <= r < ROOM and 0 <= k < ROOM else 0.0
        shutil.rmtree(self.memory, ignore_errors=True)
        write_room(self.memory, self.drifted(self.ROOM_OBJECTS), EVERYWHERE)
        with zipfile.ZipFile(self.memory / "grid.npz", "w") as archive:
            archive.writestr("resolution.npy", npy([0.1]))
            archive.writestr("origin.npy", npy([0.0, 0.0]))
            archive.writestr("solid_layer.npy", npy(turned, (ROOM, ROOM), "<f4"))
        second = import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                                       conn=self.conn, saved_dir=self.saved)
        self.assertEqual(self.changes(second), [])

    def test_an_object_known_only_roughly_needs_a_bigger_move(self):
        self.save([("chair", 3.0, 3.0, 0.3), ("tv", 7.0, 7.0, 0.05)])
        second = self.save([("chair", 3.8, 3.0, 0.3), ("tv", 7.8, 7.0, 0.05)])
        # 0.8 m each: the tv is known to 5 cm, so it moved; the chair to 30 cm, so it may not have
        self.assertEqual(self.changes(second), [("moved", "tv")])

    def test_lining_up_finds_the_turn_and_shift(self):
        old = [dict(label=l, x=x, y=y) for l, x, y in self.ROOM_OBJECTS]
        new = [dict(label=l, x=x, y=y) for l, x, y in self.drifted(self.ROOM_OBJECTS, turn=6.0, shift=(0.8, 0.2))]
        (angle, tx, ty), agreed = import_run.align_scans(old, new)
        self.assertAlmostEqual(math.degrees(angle), 6.0, delta=1.5)
        self.assertEqual(agreed, len(old))

    def test_runs_without_objects_are_compared_as_before(self):
        self.save([("chair", 3.0, 3.0)])
        (self.memory / "objects.json").unlink()
        shutil.rmtree(self.memory)
        self.memory.mkdir()
        with zipfile.ZipFile(self.memory / "grid.npz", "w") as archive:
            archive.writestr("resolution.npy", npy([0.1]))
            archive.writestr("origin.npy", npy([0.0, 0.0]))
            archive.writestr("solid_layer.npy", npy(room_layer([(2.0, 6.0, 3.0, 7.0)]), (ROOM, ROOM), "<f4"))
        second = import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                                       conn=self.conn, saved_dir=self.saved)
        self.assertEqual(self.changes(second), [("appeared", None)])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM ObjectRecord WHERE session_id = ?",
                                           (second,)).fetchone()[0], 0)

    def test_a_broken_objects_file_still_saves_the_scan(self):
        self.save([("chair", 3.0, 3.0)])
        write_room(self.memory, [], EVERYWHERE)
        (self.memory / "objects.json").write_text("{not json")
        second = import_run.import_run(self.demo_id, self.memory, db.now(), db.now(),
                                       conn=self.conn, saved_dir=self.saved)
        self.assertIsNotNone(second)


if __name__ == "__main__":
    unittest.main()
