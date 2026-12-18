# DELTA Home and the DELTA Simulator

**DELTA Home** (`home.html`) is the app for the person whose home it is:
their homes and scans, a new scan watched live, find an object, compare
two scans, and their drone. **DELTA Simulator** (`sim.html`) is the world
the drone flies in: pick a house, move its furniture, place the dock.

Both are pages of one small server, `serve.py`, which needs nothing but
Python 3. They open as windows of their own (Microsoft Edge "app" windows:
no address bar, no tabs), but they are web pages on your own computer at
`http://localhost:8777`.

## Open it

On Windows with WSL, from the repository:

```bash
git checkout delta-home-account
bash simulation/delta_desktop.sh          # starts the server, opens both windows
bash simulation/delta_desktop.sh --stop   # stops the server
```

On a Mac or Linux, from `simulation/`:

```bash
python3 web/serve.py                      # then open http://localhost:8777
google-chrome --app=http://localhost:8777 # or any browser; this gives the app window
```

The first time, make an account (it stays on your computer, in
`web/data/users.json`), then connect the drone: **Search for drones nearby**
finds `DELTA-4F2A`. The drone is simulated: its battery, temperatures and
the rest are made up, but follow what it is doing.

## The sample houses

Houses 2, 3 and 4 are in the repository (`web/sample`, about 240 MB): their
scans, 3D scans, maps, objects and the drone's own pictures. The first time
the server starts on a computer with no maps, it copies them into
`web/data`, which is your own (never in git). To start again from the
sample, stop the server, delete `web/data/houses.json`, and start it again.

To put different houses in the sample (on a computer that has them):
`python3 tools/make_sample.py h2 h3 h4`.

## What works without Habitat

| | Without Habitat | With Habitat set up (`simulation/README.md`) |
|---|---|---|
| Sign in, the drone page | yes | yes |
| Homes and scans: 3D scan, grey model, photo, floor plan, objects, occupancy, heights, What it saw, Walk | yes | yes |
| Rename, delete scans and homes, edit a home | yes | yes |
| Compare two scans | yes, with `pip install numpy opencv-python-headless` | yes |
| The Simulator: see each house's plan and layouts | yes (looking only) | yes |
| New scan, rescan, save a layout, place the dock, View in 3D | no | yes (scanning: see below) |

On Windows you can also double-click `simulation/DELTA Desktop.cmd`. It runs
from its own folder, so the repository can be anywhere.

## Scanning

A scan flies the drone in Habitat, then makes its maps. Everything it runs
is in the repository (`simulation/scan/`, `tools/lab_scan.sh`); what it
needs on the computer:

| Piece | How to get it | Needed for |
|---|---|---|
| `habitat` conda env | `simulation/README.md`, sections 3-6 | the flight |
| `brain` conda env | `bash setup/setup_brain.sh` | the flight, the map, finding objects |
| `splat` conda env (NVIDIA GPU) | `bash setup/setup_splat.sh` | the 3D scan, and the maps made from it |
| HSSD houses (~17 GB) | `simulation/README.md`, section 7 | the house it flies in |
| Fast-FoundationStereo (optional, NVIDIA GPU) | `bash setup/setup_ffs.sh` (the `ffs` env, the code in `~/third_party/Fast-FoundationStereo`, NVIDIA's c-ffs weights under their Open Model Agreement) | a sharper 3D scan; without it OpenCV stereo is used and everything else is the same |

New scan and Rescan check these first and list anything missing, so
nothing flies that can't finish. A whole scan takes about 15 minutes with
an NVIDIA GPU (the flight 4, the 3D scan 5, the maps the rest).

The flights' working files (recordings, training sets: a few GB each) go
in `~/delta-speedtest`, or the folder `DELTA_RUNS` names. They stay there
when a scan is deleted in the app.

The sample houses' saved furniture layouts and dock positions are in
`web/sample/hssd`; the server copies any your HSSD folder lacks into it when
it starts (never over your own), so a rescan flies the same house layout
from the same dock as the sample scans.

**Rescanning one room or area** lays the new part into the scan it came
from, so it needs that scan's working files. The sample houses only have
their maps here: scan the entire home once, then its rooms and areas can be
rescanned.
