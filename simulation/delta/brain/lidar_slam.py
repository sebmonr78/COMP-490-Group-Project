"""Where the drone is, from its 2D lidar: lidar SLAM with loop closures.

Every scan is matched to the whole map at its height (point-to-line ICP),
starting from where the flight controller's gyro and the axle encoder
(rolling) or the optical flow (flying) say the drone has moved since the
last frame. The map is drawn from a pose graph: a node every 0.25 m or 15
degrees, holding its scan. Between neighbouring nodes, the matcher's motion
when it agrees with the gyro and odometry, else theirs -- so a snap back onto
the old map is not taken for a step. Whenever most of a node's scan lands on
map drawn more than 5 s before, the node is tied to the node that drew it.
When a tie disagrees with the steps, or every 20 ties, every pose is solved
again (Gauss-Newton on x, y and heading) and the map redrawn: coming back to
a place corrects the path that led there, not just where the drone is now.

Tested offline on a 15-minute come-back drive (~/delta-speedtest,
state_slam.py, "version 3"): 6 cm median, 21 cm worst, where RTAB-Map was off
by 1.4 m and 4.1 m. The edge sigmas are what that drive measured against the
truth -- a calibration, to be checked on other houses.

The same interface as localize.py's localizers: frames in through `submit`,
`fix(frame_id)` for a frame's answer, every Fix hung off a graph node, and
`node_poses` holding where each node is now. A node is a pose of the left
lens, level; the lidar itself sits over the sphere's centre, half a baseline
to the lens's right.
"""

import json
import math
import threading
import time

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from delta.brain.localize import Fix, _Fixes

NODE_STEP, NODE_TURN = 0.25, math.radians(15)
TIE_AGE = 5.0                  # seconds: a match to map older than this ties two nodes
BAND = 0.3                     # metres: scans are matched to map drawn at about their own height
# Above the furniture one height looks much like another -- walls, and the
# sides of what stands tall -- so every band from TOP_BAND up can be one map:
# a flight across the room at 1.8 m is then matched to what the hovers at
# 1.5 m drew, not to a map of its own three scans old. None: a map a band.
TOP_BAND = 5
EVERY = None                   # ties between re-solves of the graph; None: it is never re-solved
CELL = 0.05                    # the map keeps one point per 5 cm cell, the first that fell in it
# ... or, with AVERAGE, the mean of the first AVERAGE points that fell in it,
# and of their wall normals. One lidar point is right to 1-3 cm and its
# normal, from seven beams, to a few degrees; a scan matched to single points
# turned by a third of a degree from frame to frame for no reason, where
# eighty points on true walls would hold it to a twentieth. 0: the first.
AVERAGE = 0

# ICP: correspondence distances, coarse to fine, and what a good match is.
SCHEDULE = [0.5] * 4 + [0.3] * 4 + [0.15] * 8
MIN_INLIERS, MAX_RMS, MAX_JUMP = 0.45, 0.06, 0.5
# A scan with fewer wall points than this is not matched at all, and a match
# with fewer of them on the map is not taken. At 60, a drone right beside a
# wall (30-57 wall points in its scan) went 40 frames on the axle alone
# while it scraped along that wall, and came out 1.1 m off.
ENOUGH = 40

# Tracking. The gyro and odometry put a frame within a centimetre or two of
# where it is, so its scan is matched to the map within TRACK of that (metres,
# a step each) -- not SCHEDULE's half metre, which is only for a drone that
# has been lost LOST_AFTER frames running. None: SCHEDULE always, as it was
# until 2026-11-10.
#
# Why: climbing on the spot, what the lidar sees changes (over a counter, to
# the wall behind it) and nothing in the map drawn lower down matches it. The
# walls that do match mostly run one way; along them nothing holds the pose,
# and the points with no true match dragged it 18-35 cm in a frame or two to
# where more of them were NEAR something (~/delta-speedtest/match_picture.py:
# 60 points' worth holding one direction, 1 to 9 the other, all of the error
# along the other). So:
#   KERNEL  each step's sigma (metres) for Welsch's weights, exp(-r^2/2s^2):
#           a point off its wall is let go of, where Huber's pulled on it
#           however far off it was. None: Huber at 3 cm.
#   WEAK    points' worth. A direction fewer of the scan's points ON the map
#           (within 5 cm) hold than this is not corrected by the match: the
#           pose stays, along it, where the gyro and odometry put it. (Zhang
#           and Singh 2016's solution remapping, as LOAM does.) None: never.
#   WIDEN   every frame gone without a match taken, TRACK (and KERNEL) reach
#           this much further, as a share of themselves. 0: they do not --
#           tried at 0.25 it mended one slip (setting off, the axle counted
#           1.5 cm a frame of a true 3.5, and four frames without a match put
#           the drone past 15 cm of reach) and made the long route worse on
#           five nudges of six.
#
# Measured on six recorded drives with four to six nudges each (1e-7 rad on
# the gyro; slam_eval.py), median error, typical / worst nudge: the old
# 23-stop route 33 / 52 cm -> 7.5 / 18 cm; the others 1.4-6.9 -> 1.1-4.7 cm.
# With this the graph is never re-solved (EVERY, SOLVE_ON_SNAP): its
# re-solves moved the drone 8-31 cm at once, and more often to the worse.
#   TURN_GAIN  the share of the match's turn that is taken each frame; the
#           rest stays with the gyro. A match's heading is right to about a
#           third of a degree, the gyro's turn over a frame to a twentieth:
#           taken whole, each new node was drawn with the match's third of
#           a degree, the next scans matched to it, and along one 9 m drive
#           into new rooms the heading walked off by 1.8 degrees -- 30 cm at
#           the far end of the house, for good. None: taken whole.
#           At 0.2 with ENOUGH at 40, nine recorded drives with three nudges
#           each: all 0.7-6.7 cm (the old route 2.9; the half-speed turn drive
#           5.9, from 31) but the one that scrapes along a wall, 56 from 118.
TRACK = [0.15] * 8
TURN_GAIN = 0.2
KERNEL = [0.08, 0.08, 0.06, 0.06, 0.04, 0.04, 0.03, 0.03]
WEAK = 8
WIDEN = 0.0
LOST_AFTER = 10

# Correcting itself from its own map. Tracking only ever looks 15 cm round
# the pose, so a drift it has picked up -- a heading slipped by two degrees,
# a metre scraped along a wall the axle did not count -- stays for good, and
# back in a room mapped before it draws the walls a second time beside the
# first. So at every new node the scan is also laid on the OLD map (drawn
# OLD seconds or more before: another visit) at every place within REACH of
# the pose and every heading within SWING, and scored by how much of it lies
# on that map (search, below). A correction is believed only when
#   the best place scores CLEAR[0] or more, and CLEAR[1] more than any place
#     15 cm or more from it (a corridor scores the same all along: no);
#   refined, both directions are held by HELD points' worth on the old map;
#   and RUN nodes in a row say the same, within SAME (metres, radians).
# Then those nodes are tied to the old ones and the graph re-solved: the
# path since bends back onto the old map, and the map is redrawn from it.
# (Cartographer and slam_toolbox accept a loop closure the same way: a
# search window, a minimum score, a chain of scans.)
# AUTO_TIES: the ties of before, one whenever most of a tracked scan landed
# on map older than TIE_AGE -- taken on tracking's word alone.
RELOCATE = False
AUTO_TIES = True
OLD = 60.0
REACH = 0.5
SWING = 4                      # degrees
CLEAR = (0.55, 0.08)
HELD = 12
RUN = 3
SAME = (0.06, math.radians(0.6))

# A real lidar's ring is swept, not taken at once: the LD06 turns ten times
# a second, so its first beam is a tenth of a second older than its last, and
# a drone turning 60 degrees a second has turned 6 degrees in between. Laid
# down as one instant the room is sheared, the match pulls the heading half
# that turn every frame, and on the bench (bench_drive.py --sweep=1) the
# position was 12 m out by the end of a route. SWEEP is the share of the
# time between frames the ring took (beam 0 first, the last beam at the
# frame's moment); each beam is put back where the gyro and odometry say
# the drone was when it was cast. 0: the ring was taken at once (the
# window's lidar still is).
SWEEP = 0.0

# The ring is only level if what carries the lidar is. Rolling, the lidar is
# 19 cm off the floor: tipped 2 degrees, the beams on the low side meet the
# floor 5 m out and come back as an arc of wall that is not there -- and that
# moves as the drone wobbles. On the bench (--tilt=2) the old route went from
# 8 to 18 cm. With the tilt the flight controller reports for the lidar's
# platform (frame.lidar_tilt: pitch, roll in degrees; None if it is not
# sent), a return from further than FLOOR[1] of the way to where its beam
# would meet the floor -- the tilt taken FLOOR[0] degrees worse than
# reported, the IMU's own error -- is left out. None: every return is kept.
FLOOR = None

# Scraping along a wall. The axle only counts rolling along the heading:
# pressed against a wall at an angle the cage slides along it, 3.5 cm a frame
# of which the axle counts the forward 1.5, and nothing in the scan holds the
# pose ALONG that wall (it is the one direction WEAK leaves to the axle). The
# brain was 1.1 m out after four seconds of it. But the match does say, every
# frame, that the drone did not move INTO the wall, where the axle's step
# along the heading says it did. Sliding is what fits both: the true step has
# the axle's part along the heading and the match's part across the wall, and
# those two fix it -- the rest of it, along the wall, is
#     (the match's correction across the wall) x (left . along) / (left . across).
# SLIDE = (a, b, c, d): taken only while the drone rolls with something
# within b metres of it, one direction held and one not, and the slide so
# worked out -- smoothed, a share c of each frame's -- has been over a metres
# a frame for d frames running (what those frames slid is then taken at
# once); never when the wall is square to the heading (no telling then).
SLIDE = (0.01, 0.35, 0.3, 3)

# In the air. Each height band's map is its own: nothing ties the map drawn
# from 1.5 m to the one drawn from the floor but the pose the drone had when
# it drew them. Matched to the high map through a hover, the pose was pulled
# 15-20 cm and a degree to wherever that map happened to lie, the new nodes
# drawn there, and the next hover pulled by those. AIR_MATCH False: flying,
# the pose is the gyro's and the optical flow's alone (a hover of 20 s costs
# them about 3 cm), the high map is drawn from that, and the floor's map
# fixes the pose again on landing.
AIR_MATCH = True

# Picked up and put down somewhere else. Nothing the drone carries says so:
# the axle did not roll, the flow saw nothing. Left alone, the brain turned a
# new node at the old pose, matched the next scans to that, and drew the new
# room over the old one -- 10 to 17 m out for the rest of the drive, and the
# map spoiled (bench_drive.py's teleport step). What does say so is the map:
# the scan lies across walls that were mapped, and on none of them.
#   DOUBT = (covered, on, frames): a scan not matched, with `covered` of its
#     points within half a metre of the band's map (the place IS mapped) and
#     under `on` of them within 7 cm of it, is a contradiction; nothing is
#     drawn while there is one, and after `frames` of them running the drone
#     is LOST: every fix says so (ok False: the mapper holds off).
#   Lost, every LOOK frames the scan is laid on the whole of the band's map,
#     every place and heading (locate, below). FOUND = (score, lead): the
#     best place must score that much, by that much more than any other
#     place; refined, both directions held; and twice running, the second
#     where the first said after the turn and roll in between (TWICE: metres,
#     radians). Then it is there: a new node, tied to the old one that drew
#     most of what it lies on, and tracking goes on.
AWARE = True
DOUBT = (0.6, 0.25, 4)
LOOK = 10
FOUND = (0.5, 0.06)
TWICE = (0.3, math.radians(6.0))

# The gyro's own drift. A gyro's heading creeps at a rate that hardly
# changes from minute to minute (this one's: about 0.02 degrees a second,
# 1.2 a minute). Where the scan holds the heading well the match takes it
# out as it comes. Where it does not -- through a doorway into a room not
# yet mapped, or with a match not taken -- it goes into the pose, and so
# into the map drawn from there on: on three live drives of the old route
# the heading was 1.2 degrees off by the tenth stop, the position 20-34 cm,
# until the drone was back in the first rooms. But the drift shows: the pose's
# heading less the gyro's falls steadily, and the slope of that over the
# last GYRO_DRIFT[0] seconds of matches taken (at least GYRO_DRIFT[1] seconds
# of them) is the drift, to a few thousandths of a degree a second. It is
# taken off every turn the gyro reports -- never more than GYRO_DRIFT[2]
# radians a second, and changed by no more than GYRO_DRIFT[3] at a time (once
# a second or so). None: the gyro is used as it reads.
GYRO_DRIFT = (180.0, 40.0, 0.001, 0.00003)

# The gyro drifts about 0.002 degrees a frame; a match that turns the heading
# by more than this in one frame is wrong, however well it fits (live runs
# showed 1-4 degree slips from matches with 99% inliers). It is done again
# with the gyro's heading held, moving the pose only.
MAX_TURN = math.radians(0.5)

# A step from the matcher is trusted when it is within this of the gyro and
# odometry's: metres, metres per metre moved, degrees -- plus AGREE_PER_DEGREE
# degrees for every degree the step turned.
AGREE = (0.015, 0.02, 0.25)
AGREE_PER_DEGREE = 0.0

# A step that fell back on the gyro and odometry (they and the matcher
# disagreed) also re-solves the graph at once, when ties are waiting.
SOLVE_ON_SNAP = False

# Keep a re-solve only if the scan of the moment fits what was mapped here
# more than TIE_AGE before at least about as well after it as before: one
# that moved the drone off the map it had seen is undone, and the ties that
# asked for it dropped.
CHECK_SOLVES = False
CHECK = (0.10, 0.10)           # metres: a scan point fits within this; share it may lose
# How the fit is judged: "share" (CHECK above), or "pull": matched again to
# the old map from the re-solved pose, how far the match moves it -- undone
# if over CHECK_PULL more than before. A slide along a wall keeps every
# point on its wall; only the match sees it.
CHECK_MODE = "share"
CHECK_PULL = 0.05

# Edge sigmas: (m, m per m moved, deg, deg per m moved); ties (m, deg).
SIGMA = {"matched": (0.012, 0.01, 0.15, 0.3), "dead": (0.012, 0.02, 0.1, 0.3), "tie": (0.015, 0.2)}


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


def _inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2]])


def scan_lines(ranges, bearings, points=None):
    """The scan's points that lie on a straight wall, in the body frame
    (forward, left), and each one's wall normal. A beam counts when it and
    its three neighbours either side all came back and lie on a line no
    longer than 80 cm: corners and clutter are left out. points: where
    each beam ended, if not simply along its bearing (a swept ring)."""
    r = np.where(np.isfinite(ranges), ranges, 0.0)
    ok = np.isfinite(ranges) & (ranges > 0.15) & (ranges < 10.0)
    p = np.stack([r * np.cos(bearings), r * np.sin(bearings)], axis=1) if points is None else points
    n = len(r)
    win = (np.arange(n)[:, None] + np.arange(-3, 4)[None, :]) % n
    good = ok[win].all(axis=1)
    q = p[win]
    q = q - q.mean(axis=1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q) / 7)
    span = np.linalg.norm(p[win[:, -1]] - p[win[:, 0]], axis=1)
    line = good & (w[:, 0] < 0.03 * np.maximum(w[:, 1], 1e-12)) & (span < 0.8)
    a = np.arctan2(v[:, 1, 1], v[:, 0, 1]) + math.pi / 2
    return p[line], np.stack([np.cos(a[line]), np.sin(a[line])], axis=1)


def icp(pose, src, tree, mp, mn, schedule=None, hold_heading=False, kernel=None, weak=None, told=None):
    """Point-to-line ICP of body points `src` onto map points `mp` (normals
    `mn`), from `pose`. Returns pose, inlier share, rms, which map points
    the inliers landed on. `hold_heading` moves the pose but never turns it.
    `kernel` and `weak`: KERNEL and WEAK above; with a kernel the inliers
    are the points ON the map (within 5 cm), not near it."""
    x, y, th = pose
    k = r = idx = None
    for step, maxd in enumerate(SCHEDULE if schedule is None else schedule):
        w = src @ _rot(th).T + (x, y)
        dist, idx = tree.query(w, distance_upper_bound=maxd)
        k = np.isfinite(dist)
        if k.sum() < ENOUGH:
            return pose, 0.0, 1.0, np.zeros(0, int)
        q, nr, ps = mp[idx[k]], mn[idx[k]], src[k]
        r = np.sum((w[k] - q) * nr, axis=1)
        c, s = math.cos(th), math.sin(th)
        dth = np.stack([-s * ps[:, 0] - c * ps[:, 1], c * ps[:, 0] - s * ps[:, 1]], axis=1)
        J = np.stack([nr[:, 0], nr[:, 1], np.sum(nr * dth, axis=1)], axis=1)
        if kernel is None:
            wt = np.minimum(1.0, 0.03 / np.maximum(np.abs(r), 1e-9))     # Huber at 3 cm
        else:
            wt = np.exp(-0.5 * (r / kernel[min(step, len(kernel) - 1)]) ** 2)
        if weak is None:
            if hold_heading:
                J = J[:, :2]
            H = J.T @ (J * wt[:, None]) + np.diag([1e-6, 1e-6, 1e-4][:J.shape[1]])
            d = -np.linalg.solve(H, J.T @ (wt * r))
        else:
            # x and y only along what the points ON the map hold.
            H = J.T @ (J * wt[:, None]) + np.diag([1e-6, 1e-6, 1e-4])
            on = np.abs(r) < 0.05
            val, vec = np.linalg.eigh(nr[on].T @ nr[on])
            held = int((val >= weak).sum())
            if told is not None:                       # which directions the map held, which it did not
                told.update(held=vec[:, val >= weak], loose=vec[:, val < weak])
            B = np.zeros((3, held + (0 if hold_heading else 1)))
            B[:2, :held] = vec[:, val >= weak]
            if not hold_heading:
                B[2, -1] = 1.0
            d = B @ -np.linalg.solve(B.T @ H @ B, B.T @ (J.T @ (wt * r))) if B.shape[1] else np.zeros(3)
        x, y = x + d[0], y + d[1]
        th = th if hold_heading else th + d[2]
    if kernel is not None:
        on = np.abs(r) < 0.05
        rms = float(np.sqrt(np.mean(r[on] ** 2))) if on.sum() >= ENOUGH else 1.0
        return np.array([x, y, th]), on.sum() / len(src), rms, idx[k][on]
    rms = float(np.sqrt(np.mean(np.minimum(r ** 2, 0.15 ** 2))))
    return np.array([x, y, th]), k.sum() / len(src), rms, idx[k]


def search(pose, pts, mp, reach, swing, cell=CELL, sigma=0.05):
    """Where round `pose` the scan `pts` (body frame) best lies on the map
    points `mp`: every place within `reach` metres, a cell apart, at every
    heading within `swing` degrees, a degree apart -- each scored by the
    share of the scan on the map (1 on a map point, falling off over
    `sigma`). Returns the best pose, its score, and the best score of any
    place 15 cm or more from it."""
    far = float(np.max(np.linalg.norm(pts, axis=1))) + reach + 4 * cell
    lo = pose[:2] - far
    n = int(math.ceil(2 * far / cell)) + 1
    ij = np.floor((mp - lo) / cell).astype(int)
    ok = np.all((ij >= 0) & (ij < n), axis=1)
    empty = np.ones((n, n), np.uint8)
    empty[ij[ok, 1], ij[ok, 0]] = 0
    sigmas = np.minimum(cv2.distanceTransform(empty, cv2.DIST_L2, 3) * (cell / sigma), 8.0)
    like = np.exp(-0.5 * sigmas ** 2).astype(np.float32)

    h = int(round(reach / cell))
    turns = np.radians(np.arange(-swing, swing + 1))
    S = np.zeros((len(turns), 2 * h + 1, 2 * h + 1), np.float32)
    for a, t in enumerate(turns):
        w = pts @ _rot(pose[2] + t).T + pose[:2]
        for x, y in np.floor((w - lo) / cell).astype(int):
            S[a] += like[y - h:y + h + 1, x - h:x + h + 1]
    S /= len(pts)

    a, y, x = np.unravel_index(int(np.argmax(S)), S.shape)
    yy, xx = np.ogrid[:2 * h + 1, :2 * h + 1]
    away = (yy - y) ** 2 + (xx - x) ** 2 >= 3 ** 2
    best = np.array([pose[0] + (x - h) * cell, pose[1] + (y - h) * cell, pose[2] + turns[a]])
    return best, float(S[a, y, x]), float(S[:, away].max())


def locate(pts, mp, cell=0.1, every=3, sigma=0.1):
    """Where on the whole of the map `mp` the scan `pts` (body frame) best
    lies: every place, `cell` apart, at every heading, `every` degrees apart,
    scored by the share of the scan on the map (1 on a map point, falling off
    over `sigma`). Returns the best pose, its score, and the best score of
    any other place (half a metre or more away, or turned 10 degrees or
    more)."""
    far = min(float(np.max(np.linalg.norm(pts, axis=1))), 10.0)
    pts = pts[np.linalg.norm(pts, axis=1) <= far]
    r = int(math.ceil(far / cell)) + 1
    lo = mp.min(axis=0) - (r + 2) * cell
    n = np.ceil((mp.max(axis=0) + (r + 2) * cell - lo) / cell).astype(int) + 1
    empty = np.ones((n[1], n[0]), np.uint8)
    ij = np.floor((mp - lo) / cell).astype(int)
    empty[ij[:, 1], ij[:, 0]] = 0
    sigmas = np.minimum(cv2.distanceTransform(empty, cv2.DIST_L2, 3) * (cell / sigma), 8.0)
    like = np.exp(-0.5 * sigmas ** 2).astype(np.float32)

    tops = []                                           # (score, x, y, heading) of each heading's best two places
    for degrees in range(0, 360, every):
        th = math.radians(degrees)
        c = np.floor(pts @ _rot(th).T / cell).astype(int) + r
        scan = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
        np.add.at(scan, (c[:, 1], c[:, 0]), 1.0)
        score = cv2.matchTemplate(like, scan, cv2.TM_CCORR) / len(pts)
        for _ in range(2):
            i, j = np.unravel_index(int(np.argmax(score)), score.shape)
            tops.append((float(score[i, j]), lo[0] + (j + r + 0.5) * cell, lo[1] + (i + r + 0.5) * cell, th))
            score[max(0, i - 5):i + 6, max(0, j - 5):j + 6] = 0.0

    tops.sort(key=lambda t: -t[0])
    best = tops[0]
    other = 0.0
    for t in tops[1:]:
        if math.hypot(t[1] - best[1], t[2] - best[2]) >= 0.5 or abs(float(_wrap(t[3] - best[3]))) >= math.radians(10.0):
            other = t[0]
            break
    return np.array(best[1:]), best[0], other


class Graph:
    """Nodes (x, y, heading of the lidar) with their scans, and edges:
    measured relative poses with sigmas. Gauss-Newton over all of it, with
    the first node held."""

    def __init__(self):
        self.X = np.zeros((0, 3))
        self.scans, self.bands, self.stamps, self.seeds = [], [], [], []
        self.edges = []                 # (i, j, z, sigma_xy, sigma_th, is_tie)

    def add(self, pose, pts, nrm, band, stamp, seed):
        self.X = np.vstack([self.X, pose])
        self.scans.append((pts, nrm))
        self.bands.append(band)
        self.stamps.append(stamp)
        self.seeds.append(seed)
        return len(self.X) - 1

    def drawn(self, j):
        pts, nrm = self.scans[j]
        R = _rot(self.X[j, 2])
        return pts @ R.T + self.X[j, :2], nrm @ R.T

    def optimise(self, iters=10):
        if not self.edges:
            return
        I = np.array([e[0] for e in self.edges])
        J = np.array([e[1] for e in self.edges])
        Z = np.array([e[2] for e in self.edges])
        W0 = np.array([[1 / e[3] ** 2, 1 / e[3] ** 2, 1 / e[4] ** 2] for e in self.edges])
        tie = np.array([e[5] for e in self.edges])
        n = len(self.X)
        r3 = np.arange(3)
        for _ in range(iters):
            xi, xj = self.X[I], self.X[J]
            ci, si = np.cos(xi[:, 2]), np.sin(xi[:, 2])
            cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
            dx, dy = xj[:, 0] - xi[:, 0], xj[:, 1] - xi[:, 1]
            lx, ly = ci * dx + si * dy, -si * dx + ci * dy             # j seen from i
            ax, ay = lx - Z[:, 0], ly - Z[:, 1]
            e = np.stack([cz * ax + sz * ay, -sz * ax + cz * ay, _wrap(xj[:, 2] - xi[:, 2] - Z[:, 2])], axis=1)
            # Huber on the ties, at 2 sigma: one bad tie cannot drag the map.
            m = np.sqrt(np.sum(e * e * W0, axis=1))
            W = W0 * np.where(tie & (m > 2.0), 2.0 / np.maximum(m, 1e-9), 1.0)[:, None]
            a = xi[:, 2] + Z[:, 2]
            ca, sa = np.cos(a), np.sin(a)
            M = np.stack([np.stack([ca, sa], 1), np.stack([-sa, ca], 1)], 1)
            dth = np.stack([cz * ly + sz * -lx, -sz * ly + cz * -lx], axis=1)
            A = np.zeros((len(I), 3, 3))
            B = np.zeros((len(I), 3, 3))
            A[:, :2, :2], A[:, :2, 2], A[:, 2, 2] = -M, dth, -1.0
            B[:, :2, :2], B[:, 2, 2] = M, 1.0
            AW, BW = A * W[:, :, None], B * W[:, :, None]
            rows, cols, vals = [], [], []
            for (p, q), blk in {(0, 0): np.einsum("eki,ekj->eij", AW, A), (0, 1): np.einsum("eki,ekj->eij", AW, B),
                                (1, 0): np.einsum("eki,ekj->eij", BW, A),
                                (1, 1): np.einsum("eki,ekj->eij", BW, B)}.items():
                ends_p, ends_q = (I, J)[p], (I, J)[q]
                rows.append(np.broadcast_to(3 * ends_p[:, None, None] + r3[None, :, None], blk.shape).ravel())
                cols.append(np.broadcast_to(3 * ends_q[:, None, None] + r3[None, None, :], blk.shape).ravel())
                vals.append(blk.ravel())
            rows.append(r3)
            cols.append(r3)
            vals.append(np.full(3, 1e9))                               # the first node held
            H = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(3 * n, 3 * n))
            b = np.zeros(3 * n)
            np.add.at(b, (3 * I[:, None] + r3).ravel(), np.einsum("eki,ek->ei", AW, e).ravel())
            np.add.at(b, (3 * J[:, None] + r3).ravel(), np.einsum("eki,ek->ei", BW, e).ravel())
            step = spsolve(H, -b).reshape(n, 3)
            self.X += step
            if np.abs(step).max() < 1e-5:
                break


class BandMap:
    """Everything mapped at one height band: points 5 cm apart (the first
    to land in a cell stays), their wall normals, and the node that drew
    each -- so a match can tell old map from new."""

    def __init__(self):
        self.chunks = []                # (points, normals, node ids), in the order drawn
        self.keys, self.tree = set(), None
        self.pts = self.nrm = self.node = None
        self.where, self.count = {}, np.zeros(0)       # AVERAGE: a cell's row, and its sightings

    @staticmethod
    def _keys(P):
        cells = np.floor(P / CELL).astype(np.int64) + (1 << 20)
        return cells[:, 0] * (1 << 21) + cells[:, 1]

    @classmethod
    def drawn_by(cls, parts):
        """A band's map from (points, normals, node) of many nodes at once,
        in node order -- for redrawing after a re-solve."""
        bm = cls()
        P = np.concatenate([p for p, _, _ in parts])
        N = np.concatenate([n for _, n, _ in parts])
        ids = np.concatenate([np.full(len(p), j) for p, _, j in parts])
        if AVERAGE:
            keys, first, cell, seen = np.unique(cls._keys(P), return_index=True, return_inverse=True,
                                                return_counts=True)
            mean = np.stack([np.bincount(cell, P[:, 0]), np.bincount(cell, P[:, 1])], axis=1) / seen[:, None]
            same = np.where((np.sum(N * N[first][cell], axis=1) < 0)[:, None], -N, N)
            normal = np.stack([np.bincount(cell, same[:, 0]), np.bincount(cell, same[:, 1])], axis=1)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            order = np.argsort(first)
            bm.chunks = [(mean[order], normal[order], ids[first][order])]
            bm.where = {k: i for i, k in enumerate(keys[order].tolist())}
            bm.count = np.minimum(seen[order], AVERAGE).astype(float)
            bm.keys = set(keys.tolist())
            return bm
        keys, first = np.unique(cls._keys(P), return_index=True)
        first.sort()
        bm.chunks = [(P[first], N[first], ids[first])]
        bm.keys = set(keys.tolist())
        return bm

    def add(self, P, N, node):
        keys, first = np.unique(self._keys(P), return_index=True)
        if AVERAGE:
            return self._add_to_means(P[first], N[first], keys, node)
        new = np.array([k not in self.keys for k in keys.tolist()], bool)
        if new.any():
            keep = first[new]
            self.keys.update(keys[new].tolist())
            self.chunks.append((P[keep], N[keep], np.full(len(keep), node)))
            self.tree = None

    def _add_to_means(self, P, N, keys, node):
        """Each point into its cell's mean (up to AVERAGE of them); a cell
        seen for the first time is `node`'s."""
        self.arrays() if len(self.chunks) > 1 else None
        pts, nrm, ids = self.chunks[0] if self.chunks else (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, int))
        rows = np.array([self.where.get(k, -1) for k in keys.tolist()])
        known = rows >= 0

        if known.any():
            r = rows[known]
            more = self.count[r] < AVERAGE
            r, p, n = r[more], P[known][more], N[known][more]
            c = self.count[r]
            n = np.where((np.sum(n * nrm[r], axis=1) < 0)[:, None], -n, n)
            pts[r] += (p - pts[r]) / (c + 1.0)[:, None]
            turned = nrm[r] * c[:, None] + n
            nrm[r] = turned / np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-9)
            self.count[r] = c + 1.0

        if (~known).any():
            fresh = keys[~known].tolist()
            self.where.update({k: len(pts) + i for i, k in enumerate(fresh)})
            self.keys.update(fresh)
            pts = np.concatenate([pts, P[~known]])
            nrm = np.concatenate([nrm, N[~known]])
            ids = np.concatenate([ids, np.full(len(fresh), node)])
            self.count = np.concatenate([self.count, np.ones(len(fresh))])

        self.chunks = [(pts, nrm, ids)]
        self.tree = None

    def __len__(self):
        return sum(len(c[0]) for c in self.chunks)

    def arrays(self):
        if self.tree is None:
            if len(self.chunks) > 1:
                self.chunks = [tuple(np.concatenate([c[i] for c in self.chunks]) for i in range(3))]
            self.pts, self.nrm, self.node = self.chunks[0]
            self.tree = cKDTree(self.pts)
        return self.tree, self.pts, self.nrm


class LidarLocalizer:
    """Lidar SLAM, in the brain's own process (a few ms a frame)."""

    name = "lidar"

    def __init__(self, rig, ground_lens, on_graph=None, log=None):
        spec = rig.lidar or {}
        # One JSON line a scan -- what the matcher did with it -- when `log`
        # is a path: for finding the one bad match in a drive.
        self._log = open(log, "w") if log else None
        beams = int(spec.get("beams", 360))
        self.bearings = np.radians(np.arange(beams) * 360.0 / beams)
        self.above = float(spec.get("above_lens", 0.04))
        self.ground_lens = float(ground_lens)
        self.half_baseline = float(rig.baseline) / 2.0
        self.on_graph = on_graph

        self.graph = Graph()
        self.maps = {}
        self.pose = np.zeros(3)            # the lidar (sphere centre): x, y, heading
        self.seed = np.zeros(3)            # the same from the gyro and odometry alone
        self._last = None                  # (yaw reading, odometer, stamp) of the last frame
        self._pending = 0
        self._failed = 0                   # frames running whose match was not taken
        self._gyro_sum = 0.0               # the gyro's turns added up, as it reads
        self._gyro_seen = []               # (stamp, pose heading less that) at matches taken
        self._gyro_drift = 0.0             # radians a second the gyro creeps, as last worked out
        self.lost = False                  # moved without knowing where to: nothing is drawn until found
        self._doubt = 0                    # frames running the scan has contradicted the map
        self._looked = None                # (frame count, where locate said, the seed then): to be said twice
        self._since_look = 0
        self._slide = np.zeros(2)          # metres a frame it has been sliding along a wall, smoothed
        self._sliding = (0, np.zeros(2))   # frames running it has, and what they slid, not yet taken
        self._run = []                     # nodes in a row the old map corrected alike
        self._ties_waiting = []            # edge indexes of the ties since the last re-solve
        self.node_poses = {}
        self.fixes = _Fixes()
        self.stats = {"source": "lidar", "nodes": 0, "ties": 0, "solves": 0, "matched": 0, "frames": 0, "ms": 0.0,
                      "closures": 0, "moved": 0, "found": 0, "state": "tracking"}
        self._lock = threading.Lock()

    # -----------------------------------------------------------------
    # The interface
    # -----------------------------------------------------------------

    def submit(self, frame, pair):
        started = time.perf_counter()

        with self._lock:
            inliers, tied = self._update(frame)
            k = len(self.graph.X) - 1
            node = self.node_poses[k]
            pose = self._lens(self.pose)
            fix = Fix(frame=frame.id, ok=not self.lost, pose=pose, anchor=k,
                      anchor_from_base=np.linalg.inv(node) @ pose, inliers=inliers,
                      loop=tied, map=0, root_map=0, ms=(time.perf_counter() - started) * 1000.0)
            self.stats["frames"] += 1
            self.stats["ms"] = round(0.9 * self.stats["ms"] + 0.1 * fix.ms, 2)

        self.fixes.add(fix)

    def fix(self, frame_id, timeout=1.0):
        return self.fixes.wait(frame_id, timeout)

    def close(self):
        self.fixes.kill()

        if self._log is not None:
            # Where every node ended up: with each frame's pose from its
            # node, where the drive was by the end, loop closures and all.
            with self._lock:
                self._log.write(json.dumps({"final": np.round(self.graph.X, 4).tolist()}) + "\n")
            self._log.close()

    # -----------------------------------------------------------------
    # One frame
    # -----------------------------------------------------------------

    def _update(self, frame):
        yaw = frame.gyro_yaw if frame.gyro_yaw is not None else frame.imu_yaw

        # How far the drone moved since the last frame, by its own count:
        # the gyro's turn, and the axle encoder's distance (rolling) or the
        # optical flow's speed (flying).
        moved = None
        if self._last is not None:
            last_yaw, last_odometer, last_stamp = self._last
            turn = float(_wrap(yaw - last_yaw)) if yaw is not None and last_yaw is not None else 0.0
            self._gyro_sum += turn
            if GYRO_DRIFT is not None:
                turn -= self._gyro_drift * max(0.0, frame.stamp - last_stamp)
            step = np.zeros(2)
            moved = (turn, step)
            if frame.odometer is not None and last_odometer is not None:
                step[0] = frame.odometer - last_odometer
            elif frame.flow is not None:
                step[:] = np.asarray(frame.flow, float) * max(0.0, frame.stamp - last_stamp)
            for track in (self.pose, self.seed):
                mid = track[2] + turn / 2.0
                track[:2] += _rot(mid) @ step
                track[2] += turn
        self._last = (yaw, frame.odometer, frame.stamp)

        if not len(self.graph.X):
            self._add_node(np.zeros((0, 2)), np.zeros((0, 2)), self._band(frame), frame.stamp)

        if frame.lidar is None:
            return 0, 0

        ring, swept = np.asarray(frame.lidar, float), None
        tilt = getattr(frame, "lidar_tilt", None)
        if FLOOR is not None and tilt is not None:
            height = float(frame.altitude or 0.0) + self.ground_lens + self.above
            pitch, roll = math.radians(tilt[0]), math.radians(tilt[1])
            down = -(math.sin(pitch) * np.cos(self.bearings) + math.sin(roll) * np.sin(self.bearings))
            floor = height / np.maximum(down + math.sin(math.radians(FLOOR[0])), 1e-6)
            ring = np.where(ring > FLOOR[1] * floor, np.nan, ring)
        if SWEEP and moved is not None:
            # Each beam back where the drone was when it was cast.
            turn, step = moved
            back = (1.0 - (np.arange(len(ring)) + 1.0) / len(ring)) * SWEEP
            r = np.where(np.isfinite(ring), ring, 0.0)
            at = self.bearings - turn * back
            swept = np.stack([r * np.cos(at), r * np.sin(at)], axis=1) - back[:, None] * (_rot(-turn / 2.0) @ step)
        pts, nrm = scan_lines(ring, self.bearings, swept)
        band = self._band(frame)
        bm = self.maps.get(band)
        hit_nodes, inliers = None, 0

        note = {"frame": frame.id, "t": round(frame.stamp, 2), "band": band, "lines": len(pts),
                "alt": round(float(frame.altitude or 0.0), 3)}

        if AWARE and self.lost:
            self._look_for_itself(pts, nrm, band, frame, note)
            if self._log is not None:
                note["pose"] = [round(float(v), 3) for v in self.pose]
                self._log.write(json.dumps(note) + "\n")
            return 0, 0

        if bm is not None and len(bm) >= 300 and len(pts) >= ENOUGH and (AIR_MATCH or frame.odometer is not None):
            how = {}
            if TRACK is not None and self._failed < LOST_AFTER:
                wider = 1.0 + WIDEN * self._failed
                how = {"schedule": [d * wider for d in TRACK], "weak": WEAK,
                       "kernel": None if KERNEL is None else [k * wider for k in KERNEL]}
            else:
                note["wide"] = True
            new, share, rms, hit = icp(self.pose, pts, *bm.arrays(), **how)
            jump, turn = math.hypot(*(new[:2] - self.pose[:2])), new[2] - self.pose[2]
            note.update(share=round(float(share), 2), rms=round(rms, 3), jump=round(jump, 3),
                        turn_deg=round(math.degrees(turn), 2))
            told = {}
            if TURN_GAIN is not None and how:
                start = self.pose.copy()
                start[2] += TURN_GAIN * max(-MAX_TURN, min(MAX_TURN, turn))
                new, share, rms, hit = icp(start, pts, *bm.arrays(), hold_heading=True, told=told, **how)
                jump, turn = math.hypot(*(new[:2] - self.pose[:2])), new[2] - self.pose[2]
            elif abs(turn) >= MAX_TURN:
                new, share, rms, hit = icp(self.pose, pts, *bm.arrays(), hold_heading=True, **how)
                jump, turn = math.hypot(*(new[:2] - self.pose[:2])), 0.0
                note["held_heading"] = True
            self._failed += 1
            if share > MIN_INLIERS and rms < MAX_RMS and jump < MAX_JUMP:
                slid = np.zeros(2)
                if SLIDE is not None and frame.odometer is not None and told.get("held") is not None \
                        and told["held"].shape[1] == 1 and told["loose"].shape[1] == 1 \
                        and float(np.nanmin(ring)) < SLIDE[1]:
                    across, along = told["held"][:, 0], told["loose"][:, 0]
                    left = np.array([-math.sin(new[2]), math.cos(new[2])])
                    if abs(float(left @ across)) > 0.3:
                        slid = float(across @ (new[:2] - self.pose[:2])) * float(left @ along) / float(left @ across) * along
                self._slide = (1.0 - SLIDE[2]) * self._slide + SLIDE[2] * slid if SLIDE is not None else self._slide
                self.pose, hit_nodes, inliers = new, bm.node[hit], len(hit)
                if SLIDE is not None and math.hypot(*self._slide) > SLIDE[0] and float(slid @ self._slide) > 0.0:
                    self._sliding = (self._sliding[0] + 1, self._sliding[1] + self._slide)
                    if self._sliding[0] >= SLIDE[3]:
                        self.pose[:2] += self._sliding[1]
                        note["slid"] = [round(float(v), 3) for v in self._sliding[1]]
                        self._sliding = (self._sliding[0], np.zeros(2))
                else:
                    self._sliding = (0, np.zeros(2))
                self.stats["matched"] += 1
                self._failed = 0
                note["taken"] = True
                if GYRO_DRIFT is not None:
                    seen = self._gyro_seen
                    seen.append((frame.stamp, self.pose[2] - self._gyro_sum))
                    while seen and seen[0][0] < frame.stamp - GYRO_DRIFT[0]:
                        seen.pop(0)
                    if len(seen) >= 50 and seen[-1][0] - seen[0][0] >= GYRO_DRIFT[1] and len(seen) % 10 == 0:
                        t, off = np.array(seen).T
                        slope = float(np.polyfit(t - t[0], off, 1)[0])
                        # A gyro's drift changes slowly: a slope that says otherwise is the
                        # pose's own heading going wrong, and is followed only a little.
                        wanted = max(-GYRO_DRIFT[2], min(GYRO_DRIFT[2], -slope))
                        self._gyro_drift += max(-GYRO_DRIFT[3], min(GYRO_DRIFT[3], wanted - self._gyro_drift))
                        note["gyro_drift_deg_s"] = round(math.degrees(self._gyro_drift), 4)

        if AWARE and not note.get("taken") and bm is not None and len(bm) >= 300 and len(pts) >= ENOUGH:
            tree, mp, _ = bm.arrays()
            away, _ = tree.query(pts @ _rot(self.pose[2]).T + self.pose[:2], distance_upper_bound=0.5)
            covered, on = float(np.mean(np.isfinite(away))), float(np.mean(away < 0.07))
            self._doubt = self._doubt + 1 if covered >= DOUBT[0] and on < DOUBT[1] else 0
            note["doubt"] = [self._doubt, round(covered, 2), round(on, 2)]
            if self._doubt >= DOUBT[2]:
                self.lost, self._looked, self._since_look = True, None, LOOK
                self.stats["moved"] += 1
                self.stats["state"] = "moved: looking for where I am"
                note["lost"] = True
        elif note.get("taken"):
            self._doubt = 0

        if self._log is not None:
            note["pose"] = [round(float(v), 3) for v in self.pose]
            self._log.write(json.dumps(note) + "\n")

        if AWARE and (self._doubt or self.lost):
            return 0, 0                                # nothing is drawn on a contradiction

        g = self.graph
        k = len(g.X) - 1
        if g.bands[k] == band and math.hypot(*(self.pose[:2] - g.X[k, :2])) <= NODE_STEP \
                and abs(float(_wrap(self.pose[2] - g.X[k, 2]))) <= NODE_TURN and len(g.scans[k][0]):
            return inliers, 0

        new_k = self._add_node(pts, nrm, band, frame.stamp)
        snap = False

        # The step from the last node: the matcher's, if it agrees with the
        # gyro and odometry's; theirs if not (a snap onto old map, a bad match).
        z_fe = _compose(_inverse(g.X[k]), self.pose)
        z_dr = _compose(_inverse(g.seeds[k]), self.seed)
        d = math.hypot(z_dr[0], z_dr[1])
        if hit_nodes is not None and math.hypot(*(z_fe[:2] - z_dr[:2])) < AGREE[0] + AGREE[1] * d \
                and abs(float(_wrap(z_fe[2] - z_dr[2]))) < math.radians(
                    AGREE[2] + AGREE_PER_DEGREE * abs(math.degrees(float(_wrap(z_dr[2]))))):
            a0, a1, b0, b1 = SIGMA["matched"]
            g.edges.append((k, new_k, z_fe, a0 + a1 * d, math.radians(b0 + b1 * d), False))
        else:
            a0, a1, b0, b1 = SIGMA["dead"]
            g.edges.append((k, new_k, z_dr, a0 + a1 * d, math.radians(b0 + b1 * d), False))
            snap = hit_nodes is not None

        # A tie, when most of the scan landed on map drawn TIE_AGE before.
        tied = 0
        if AUTO_TIES and hit_nodes is not None and len(hit_nodes):
            old = hit_nodes[np.asarray(g.stamps)[hit_nodes] < frame.stamp - TIE_AGE]
            if len(old) > 0.5 * len(hit_nodes):
                j = int(np.bincount(old).argmax())
                g.edges.append((j, new_k, _compose(_inverse(g.X[j]), self.pose),
                                SIGMA["tie"][0], math.radians(SIGMA["tie"][1]), True))
                self._ties_waiting.append(len(g.edges) - 1)
                self._pending += 1
                self.stats["ties"] += 1
                tied = 1

        solved = undone = False
        if self._pending and ((snap and SOLVE_ON_SNAP) or (EVERY is not None and self._pending >= EVERY)):
            solved = True
            undone = not self._solve(new_k, pts, nrm, band, frame.stamp)
        else:
            self.maps.setdefault(band, BandMap()).add(*g.drawn(new_k), new_k)

        closed = None
        if RELOCATE and not solved:
            closed = self._relocate(new_k, pts, nrm, band, frame.stamp)

        if self._log is not None:
            self._log.write(json.dumps({"frame": frame.id, "node": new_k, "step": "matched" if not snap and hit_nodes
                                        is not None else "gyro+odometry", "tie": tied, "snap": snap,
                                        "solved": solved and not undone, "undone": undone, "old map": closed,
                                        "pose": [round(float(v), 3) for v in self.pose]}) + "\n")

        return inliers, tied

    def _look_for_itself(self, pts, nrm, band, frame, note):
        """Lost: every LOOK frames, where on the whole of this band's map the
        scan lies (locate); found when two looks running agree. Then a new
        node there, tied to the old node that drew most of what it lies on."""
        self._since_look += 1
        bm = self.maps.get(band)

        if self._since_look < LOOK or bm is None or len(bm) < 300 or len(pts) < ENOUGH:
            return

        self._since_look = 0
        tree, mp, mn = bm.arrays()
        where, score, other = locate(pts, mp)
        note["look"] = [round(float(score), 2), round(float(other), 2)]

        if score < FOUND[0] or score - other < FOUND[1]:
            self._looked = None
            return

        near = np.linalg.norm(mp - where[:2], axis=1) < 11.0
        best, _, _ = search(where, pts, mp[near], 0.3, 4)
        fine, share, _, hit = icp(best, pts, cKDTree(mp[near]), mp[near], mn[near], schedule=[0.10] * 6,
                                  kernel=[0.05, 0.05, 0.04, 0.04, 0.03, 0.03], weak=WEAK)
        held = float(np.linalg.eigvalsh(mn[near][hit].T @ mn[near][hit])[0]) if len(hit) else 0.0
        note["look"] += [round(float(share), 2), round(held, 1)]

        if share < CLEAR[0] or held < HELD:
            self._looked = None
            return

        before, self._looked = self._looked, (fine, self.seed.copy())

        if before is None:
            return

        # The last look, carried on by what the gyro and axle have said since.
        carried = _compose(before[0], _compose(_inverse(before[1]), self.seed))

        if math.hypot(*(carried[:2] - fine[:2])) > TWICE[0] or abs(float(_wrap(carried[2] - fine[2]))) > TWICE[1]:
            return

        g = self.graph
        j = int(np.bincount(bm.node[near][hit]).argmax())
        self.pose = fine.copy()
        k = self._add_node(pts, nrm, band, frame.stamp)
        g.edges.append((j, k, _compose(_inverse(g.X[j]), fine), SIGMA["tie"][0], math.radians(SIGMA["tie"][1]), True))
        self.maps.setdefault(band, BandMap()).add(*g.drawn(k), k)
        self.lost, self._doubt, self._looked, self._failed = False, 0, None, 0
        self.stats["found"] += 1
        self.stats["state"] = "tracking"
        note["found"] = [round(float(v), 3) for v in fine]

    def _relocate(self, k, pts, nrm, band, stamp):
        """Lay node `k`'s scan on the old map round the pose (RELOCATE,
        above); with RUN nodes in a row agreeing, tie them to the old nodes
        and re-solve. Returns a note for the log, or None if there was too
        little old map here to say."""
        g = self.graph
        bm = self.maps.get(band)

        if bm is None or len(pts) < 60:
            self._run = []
            return None

        _, mp, mn = bm.arrays()
        old = (np.asarray(g.stamps)[bm.node] < stamp - OLD) & (np.linalg.norm(mp - self.pose[:2], axis=1) < 9.0)

        if old.sum() < 200:
            self._run = []
            return None

        mp, mn, nodes = mp[old], mn[old], bm.node[old]
        best, score, next_best = search(self.pose, pts, mp, REACH, SWING)
        note = {"score": round(score, 2), "next": round(next_best, 2)}

        if score < CLEAR[0] or score - next_best < CLEAR[1]:
            self._run = []
            return note

        fine, share, _, hit = icp(best, pts, cKDTree(mp), mp, mn, schedule=[0.10] * 6,
                                  kernel=[0.05, 0.05, 0.04, 0.04, 0.03, 0.03], weak=WEAK)
        held = float(np.linalg.eigvalsh(mn[hit].T @ mn[hit])[0]) if len(hit) else 0.0
        note.update(share=round(float(share), 2), held=round(held, 1))

        if share < CLEAR[0] or held < HELD:
            self._run = []
            return note

        off = np.array([fine[0] - self.pose[0], fine[1] - self.pose[1], float(_wrap(fine[2] - self.pose[2]))])
        note["off"] = [round(float(off[0]), 3), round(float(off[1]), 3), round(math.degrees(off[2]), 2)]
        self._run = (self._run + [(k, fine, off, int(np.bincount(nodes[hit]).argmax()))])[-RUN:]

        if len(self._run) < RUN:
            return note

        offs = np.array([r[2] for r in self._run])
        mean = offs.mean(axis=0)

        if np.abs(offs[:, :2] - mean[:2]).max() > SAME[0] or np.abs(offs[:, 2] - mean[2]).max() > SAME[1]:
            return note

        if math.hypot(mean[0], mean[1]) < 0.03 and abs(mean[2]) < math.radians(0.3):
            note["agrees"] = True                      # it is where the old map says: nothing to mend
            return note

        for kk, pose, _, j in self._run:
            g.edges.append((j, kk, _compose(_inverse(g.X[j]), pose), SIGMA["tie"][0],
                            math.radians(SIGMA["tie"][1]), True))
            self._ties_waiting.append(len(g.edges) - 1)

        self._pending += len(self._run)
        self.stats["ties"] += len(self._run)
        self.stats["closures"] += 1
        self._run = []
        self._solve(k, pts, nrm, band, stamp)
        note["mended"] = True
        return note

    def _solve(self, k, pts, nrm, band, stamp):
        """Re-solve the graph with the ties waiting, and redraw the map.
        With CHECK_SOLVES: undone -- the ties dropped -- if the scan of the
        moment fits what was mapped here more than TIE_AGE before worse
        than it did. True if kept."""
        g = self.graph
        saved = (g.X.copy(), self.maps, self.pose.copy())
        before = self._fit(self.pose, pts, band, stamp - TIE_AGE) if CHECK_SOLVES else None
        g.optimise()
        self.pose = g.X[k].copy()
        self._redraw()
        after = self._fit(self.pose, pts, band, stamp - TIE_AGE) if CHECK_SOLVES else None
        waiting, self._ties_waiting, self._pending = self._ties_waiting, [], 0

        worse = before is not None and after is not None and (
            after < before - CHECK[1] if CHECK_MODE == "share" else after > before + CHECK_PULL)
        if worse:
            g.X, self.maps, self.pose = saved
            drop = set(waiting)
            g.edges = [e for i, e in enumerate(g.edges) if i not in drop]
            self.maps.setdefault(band, BandMap()).add(*g.drawn(k), k)
            self.stats["undone"] = self.stats.get("undone", 0) + 1
            return False

        self.stats["solves"] += 1
        self.node_poses = {j: self._lens(g.X[j]) for j in range(len(g.X))}
        if self.on_graph is not None:
            self.on_graph(dict(self.node_poses))
        return True

    def _fit(self, pose, pts, band, older_than):
        """How the scan sits on wall mapped before `older_than` (a stamp), at
        `pose`: the share of its points within CHECK[0] of it ("share"), or
        how far a match to it moves the pose ("pull"). None if there is too
        little such map in reach to say."""
        bm = self.maps.get(band)
        if bm is None or len(pts) < 60:
            return None
        _, mp, mn = bm.arrays()
        old = np.asarray(self.graph.stamps)[bm.node] < older_than
        if old.sum() < 300:
            return None
        tree = cKDTree(mp[old])
        if CHECK_MODE == "pull":
            moved, share, _, _ = icp(pose, pts, tree, mp[old], mn[old], schedule=[0.3] * 4 + [0.15] * 4)
            return float(math.hypot(*(moved[:2] - pose[:2]))) if share > MIN_INLIERS else None
        w = pts @ _rot(pose[2]).T + pose[:2]
        dist, idx = tree.query(w, distance_upper_bound=0.5)
        hit = np.isfinite(dist)
        if hit.sum() < 60:
            return None
        off = np.abs(np.einsum("ij,ij->i", w[hit] - mp[old][idx[hit]], mn[old][idx[hit]]))
        return float(np.sum(off < CHECK[0]) / hit.sum())

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _band(self, frame):
        lidar_height = float(frame.altitude or 0.0) + self.ground_lens + self.above
        band = int(round(lidar_height / BAND))
        return band if TOP_BAND is None else min(band, TOP_BAND)

    def _add_node(self, pts, nrm, band, stamp):
        k = self.graph.add(self.pose.copy(), pts, nrm, band, stamp, self.seed.copy())
        self.node_poses = dict(self.node_poses)
        self.node_poses[k] = self._lens(self.pose)
        self.stats["nodes"] = k + 1
        return k

    def _redraw(self):
        """Every band's map again, from every node where it now is."""
        parts = {}
        g = self.graph
        for j in range(len(g.X)):
            if len(g.scans[j][0]):
                parts.setdefault(g.bands[j], []).append((*g.drawn(j), j))
        self.maps = {band: BandMap.drawn_by(p) for band, p in parts.items()}

    def _lens(self, centre):
        """The left lens's pose (world_from_base, level) for the lidar at
        `centre`: half a baseline to its left."""
        x, y, yaw = centre
        c, s = math.cos(yaw), math.sin(yaw)
        out = np.eye(4)
        out[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        out[:2, 3] = [x - self.half_baseline * s, y + self.half_baseline * c]
        return out
