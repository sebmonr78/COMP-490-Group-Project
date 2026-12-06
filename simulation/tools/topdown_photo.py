"""The realistic 2D top-down map: the house photographed from straight up.

Not a drawing and not a fusion of many views -- one orthographic camera
above the house, looking straight down, with its near plane set just under
the ceiling so the roof is cut away and the rooms are open.

Two things make it a MAP rather than a picture:

    * orthographic, so every pixel is the same number of centimetres
      wherever it falls -- a sofa at the edge is not stretched, and you can
      measure on it with a ruler
    * it lands in the same frame as every other map here, so the floor
      plan, the rooms and the occupancy grid lie exactly on top of it

The ceiling is cut by the camera's near plane, which is why nothing has to
be deleted from the scene: anything closer to the camera than the cut
simply is not drawn.

    python tools/topdown_photo.py --map viewer/data/102816036_truth
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MARGIN = 0.6              # metres of ground kept around the house
BIGGEST = 4200            # pixels: the longest side a render may have


def bounds(fields, indoors_only=True):
    """The box the house sits in, in map metres."""
    corners = []

    for room in fields["rooms"]:
        if indoors_only and room.get("outdoors"):
            continue

        corners.extend(room["polygons"][0])

    if not corners:
        raise SystemExit("No rooms to photograph.")

    corners = np.array(corners, float)

    return corners.min(axis=0) - MARGIN, corners.max(axis=0) + MARGIN


def photograph(low, high, cut, metres_per_pixel, scene_file, dataset_config, lit,
               ortho=None, calibrate=True):
    """One orthographic shot of everything below `cut` metres."""
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis

    width = int(round((high[0] - low[0]) / metres_per_pixel))
    height = int(round((high[1] - low[1]) / metres_per_pixel))

    if max(width, height) > BIGGEST:
        raise SystemExit(f"{width}x{height} is too big; use a coarser --resolution")

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(scene_file)
    backend.scene_dataset_config_file = str(dataset_config)
    backend.enable_physics = False
    backend.gpu_device_id = -1

    if not lit:
        # A map wants even exposure, not atmosphere: unlit, every surface
        # shows its own colour, and a dark corner of the house reads as
        # well as a bright one.
        backend.override_scene_light_defaults = True
        backend.scene_light_setup = habitat_sim.gfx.NO_LIGHT_KEY

    camera = habitat_sim.CameraSensorSpec()
    camera.uuid = "above"
    camera.sensor_type = habitat_sim.SensorType.COLOR
    camera.sensor_subtype = habitat_sim.SensorSubType.ORTHOGRAPHIC
    camera.resolution = [height, width]
    camera.position = [0.0, 0.0, 0.0]
    camera.ortho_scale = metres_per_pixel if ortho is None else ortho

    # The camera hangs well above the house and looks down. Its near plane
    # sits at the cut, so the ceiling -- and the roof, and anything else
    # overhead -- falls in front of the camera and is never drawn.
    overhead = cut + 12.0
    camera.near = 12.0
    camera.far = overhead + 2.0

    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [camera]

    simulator = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))

    def shot(middle):
        state = habitat_sim.AgentState()

        # Map frame (x across, y along) back to Habitat's (x, y up, z).
        state.position = np.array([middle[0], overhead, -middle[1]], np.float32)
        state.rotation = quat_from_angle_axis(-np.pi / 2, np.array([1.0, 0.0, 0.0]))

        simulator.get_agent(0).set_state(state)

        return simulator.get_sensor_observations()["above"][:, :, :3]

    try:
        middle = (low + high) / 2.0
        picture = shot(middle)
        scale = (measure_scale(shot, middle, metres_per_pixel) if calibrate
                 else metres_per_pixel)
    finally:
        simulator.close()

    return picture, scale


def measure_scale(shot, middle, asked):
    """How many metres a pixel really is, measured rather than assumed.

    `ortho_scale` is not documented as metres per pixel and is not, so the
    camera is simply moved a known distance and the picture is asked how
    far it slid. Two shots and a correlation, and the answer holds whatever
    the simulator means by its own setting.
    """
    step = 2.0
    here = cv2.cvtColor(shot(middle), cv2.COLOR_RGB2GRAY).astype(np.float32)
    there = cv2.cvtColor(shot(middle + np.array([step, 0.0])),
                         cv2.COLOR_RGB2GRAY).astype(np.float32)

    (slid, _), _ = cv2.phaseCorrelate(here, there)

    if abs(slid) < 1.0:
        print(f"  warning    could not measure the scale; assuming {asked} m/px")
        return asked

    return step / abs(slid)


def lift(picture, gamma):
    """Open the shadows, so a dark corner of the house can still be read.

    Flat colour already removes the lamps, but a material that is nearly
    black stays nearly black. A map is for reading, so the brightest part
    of the house is pulled up to white and the midtones are lifted with it.
    Nothing moves, so measuring on the picture is unaffected.
    """
    bright = picture.astype(np.float32) / 255.0
    brightest = float(np.percentile(bright, 99.5))

    bright = np.clip(bright / max(brightest, 0.25), 0, 1) ** (1.0 / gamma)

    return (bright * 255).astype(np.uint8)


def mask_to_rooms(picture, fields, low, metres_per_pixel):
    """Everything outside the rooms faded out, so the house stands alone."""
    height, width = picture.shape[:2]
    inside = np.zeros((height, width), np.uint8)

    for room in fields["rooms"]:
        if room.get("outdoors"):
            continue

        loop = np.array(room["polygons"][0], float)
        columns = (loop[:, 0] - low[0]) / metres_per_pixel

        # The picture's rows run down the screen; the map's y runs up it.
        rows = height - (loop[:, 1] - low[1]) / metres_per_pixel

        cv2.fillPoly(inside, [np.stack([columns, rows], axis=1).round().astype(np.int32)], 1)

    # A little growth, so a wall is not shaved off at the room's edge.
    inside = cv2.dilate(inside, np.ones((9, 9), np.uint8))

    out = picture.copy()
    out[inside == 0] = (out[inside == 0] * 0.25 + 10).astype(np.uint8)

    return out


def main(args):
    from delta.sim import load_project_config, resolve_dataset_paths

    where = Path(args.map)
    fields = json.loads((where / "map.json").read_text())

    config = load_project_config()
    _, dataset_config, scene_file, _ = resolve_dataset_paths(config)

    low, high = bounds(fields)
    cut = args.cut

    print(f"{fields['name']}")
    print(f"  area       {high[0] - low[0]:.1f} x {high[1] - low[1]:.1f} m, "
          f"cut at {cut:.2f} m")

    # `ortho_scale` is not metres per pixel: measured, the camera covers
    # 1 / ortho_scale metres across the picture, whatever its size. That is
    # the first guess -- and then it is checked, because a setting whose
    # meaning has to be measured is a setting that can change.
    wide = max(int(round((high[0] - low[0]) / args.resolution)), 1)
    ortho = 1.0 / (wide * args.resolution)
    real = None

    for _ in range(3):
        picture, real = photograph(low, high, cut, args.resolution,
                                   scene_file, dataset_config, args.lit, ortho=ortho)

        if abs(real / args.resolution - 1.0) <= 0.02:
            break

        ortho *= real / args.resolution

    print(f"  picture    {picture.shape[1]} x {picture.shape[0]} px, "
          f"asked {args.resolution * 100:.1f} cm per pixel, "
          f"measured {real * 100:.2f}")

    if args.gamma > 1.0:
        picture = lift(picture, args.gamma)

    out = PROJECT_ROOT / "outputs" / "viewer_check"
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out / "F_topdown_photo.png"), picture[:, :, ::-1])
    cv2.imwrite(str(out / "F_topdown_rooms.png"),
                mask_to_rooms(picture, fields, low, args.resolution)[:, :, ::-1])

    # Where the picture sits in the world, so every other map lies on it.
    placing = {
        "origin": [round(float(low[0]), 3), round(float(low[1]), 3)],
        "metres_per_pixel": args.resolution,
        "size": [picture.shape[1], picture.shape[0]],
        "cut_height": cut,
        "up": "+y of the map is up the picture",
    }

    (where / "topdown.json").write_text(json.dumps(placing, indent=1))
    cv2.imwrite(str(where / "topdown.png"), picture[:, :, ::-1])

    print(f"  {out / 'F_topdown_photo.png'}")
    print(f"  {out / 'F_topdown_rooms.png'}")
    print(f"  placed     {where / 'topdown.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="an export folder")
    parser.add_argument("--cut", type=float, default=2.2,
                        help="metres above the floor to cut the ceiling at")
    parser.add_argument("--resolution", type=float, default=0.01,
                        help="metres per pixel")
    parser.add_argument("--gamma", type=float, default=1.8, help="how far to lift the shadows")
    parser.add_argument("--lit", action="store_true",
                        help="keep the scene's own lighting instead of flat colour")

    main(parser.parse_args())
