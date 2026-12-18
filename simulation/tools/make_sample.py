"""Copy some houses' maps from web/data (not in git) into web/sample (in
git), so anyone who clones the repository sees them in DELTA Home and the
Simulator without Habitat or a scan of their own. web/serve.py copies
web/sample into web/data the first time it starts on a computer with no maps.

    python3 tools/make_sample.py              Houses 2, 3 and 4
    python3 tools/make_sample.py h2 h3        just these

What goes in, per house: its entry in houses.json, every scan's folder and
3D scan (.splat) -- the views, maps, objects and pictures the app shows --
and the Simulator's plan of the house with its saved layouts (lab/SCENE).
What stays out: accounts and sign-ins, jobs, the trash, compare results
(made again on demand), and files the app no longer reads (cloud.bin).
"""

import json
import shutil
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
DATA = WEB / "data"
SAMPLE = WEB / "sample"
LEAVE = shutil.ignore_patterns("cloud.bin", "*.before_*", "*.part")


def hssd_extras(house):
    """What a scan of this house needs that lives beside HSSD, not in the
    maps: its saved layouts (SCENE__VERSION.scene_instance.json, which
    the Simulator writes) and where its dock stands (SCENE_dock.json).
    serve.py puts them into each computer's HSSD folder."""
    import os

    sys.path.insert(0, str(WEB.parent / "scan"))
    import where

    scene = house["scene"]
    wanted = [f"scenes-uncluttered/{scene}__{v['id']}.scene_instance.json"
              for v in house.get("versions", []) if v.get("id")]
    wanted.append(f"generated_navmeshes/{scene}_dock.json")
    for part in wanted:
        if (where.HSSD / part).exists():
            os.makedirs(SAMPLE / "hssd" / Path(part).parent, exist_ok=True)
            shutil.copy2(where.HSSD / part, SAMPLE / "hssd" / part)


def main(wanted):
    houses = json.loads((DATA / "houses.json").read_text())["houses"]
    keep = [h for h in houses if h["id"] in wanted]
    missing = set(wanted) - {h["id"] for h in keep}
    if missing:
        raise SystemExit(f"no such house: {', '.join(sorted(missing))}")

    if SAMPLE.exists():
        shutil.rmtree(SAMPLE)
    SAMPLE.mkdir(parents=True)

    for house in keep:
        for scan in house["maps"]:
            shutil.copytree(DATA / scan["folder"], SAMPLE / scan["folder"], ignore=LEAVE)
            splat = DATA / f"{scan['folder']}.splat"
            if splat.exists():
                shutil.copy2(splat, SAMPLE / f"{scan['folder']}.splat")
        if (DATA / "lab" / house["scene"]).exists():
            shutil.copytree(DATA / "lab" / house["scene"], SAMPLE / "lab" / house["scene"], ignore=LEAVE)

        hssd_extras(house)

    for shared in ("sprites", "catalogue.json"):
        source = DATA / "lab" / shared
        if source.is_dir():
            shutil.copytree(source, SAMPLE / "lab" / shared)
        elif source.exists():
            shutil.copy2(source, SAMPLE / "lab" / shared)

    (SAMPLE / "houses.json").write_text(json.dumps({"houses": keep}, indent=1))
    size = sum(f.stat().st_size for f in SAMPLE.rglob("*") if f.is_file())
    print(f"{len(keep)} houses, {sum(len(h['maps']) for h in keep)} scans -> {SAMPLE} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["h2", "h3", "h4"])
