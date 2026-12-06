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
| New scan, rescan, save a layout, place the dock, View in 3D | no | yes |

Scanning also needs the HSSD houses (`~/habitat-data`) and the scan
pipeline in `~/delta-speedtest`, which are not in the repository yet.
