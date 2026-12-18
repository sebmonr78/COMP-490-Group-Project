"""Where a scan's pieces are on this computer -- one place for all of them,
so the repository can be cloned anywhere and conda installed anywhere.
Standard library only: the server (web/serve.py) reads it too.

    SIM      simulation/, wherever the repository is
    RUNS     the flights' working files (recordings, splat training sets):
             $DELTA_RUNS, else ~/delta-speedtest. Big (a few GB a scan); kept
             out of the repository.
    python(env)   a conda env's python, or None when that env isn't there
    FFS_REPO      Fast-FoundationStereo, if installed ($FFS_REPO, else
                  ~/third_party/Fast-FoundationStereo); optional
    YOLOE         the object finder's weights (setup/setup_brain.sh puts
                  them in simulation/weights)
"""
import os
import shutil
import subprocess
from pathlib import Path

SIM = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("DELTA_RUNS") or Path.home() / "delta-speedtest")
SPLAT = RUNS / "splat"
FFS_REPO = Path(os.environ.get("FFS_REPO") or Path.home() / "third_party" / "Fast-FoundationStereo")
FFS_WEIGHTS = FFS_REPO / "weights" / "c-ffs" / "model_best_bp2_serialize.pth"
# The HSSD houses, as delta/sim.py finds them (config/project.json).
HSSD = Path(os.path.expanduser(os.environ.get("HABITAT_DATA_PATH") or "~/habitat-data/versioned_data/hssd-hab"))


def conda_root():
    """conda's own folder: $CONDA_ROOT, the usual install places, or what
    `conda info --base` says."""
    if os.environ.get("CONDA_ROOT"):
        return Path(os.environ["CONDA_ROOT"])
    for name in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        if (Path.home() / name / "envs").is_dir():
            return Path.home() / name
    conda = shutil.which("conda") or os.environ.get("CONDA_EXE")
    if conda:
        try:
            got = subprocess.run([conda, "info", "--base"], capture_output=True, text=True, timeout=20)
            if got.returncode == 0 and got.stdout.strip():
                return Path(got.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    return Path.home() / "miniconda3"


CONDA = conda_root()


def python(env):
    """That conda env's python, or None if this computer doesn't have it."""
    path = CONDA / "envs" / env / "bin" / "python"
    return path if path.exists() else None


def yoloe():
    """The YOLOE weights: simulation/weights (setup_brain.sh), else the
    spatial-agent-12 copy some of us have."""
    for path in (SIM / "weights" / "yoloe-11l-seg.pt",
                 Path.home() / "spatial-agent-12" / "weights" / "yoloe-11l-seg.pt"):
        if path.exists():
            return path
    return None


def has_ffs():
    return python("ffs") is not None and FFS_WEIGHTS.exists()


def scan_missing(scene=None):
    """What this computer lacks to fly and map a scan, in plain words with
    the command that fixes each (empty: it can). `scene`: that HSSD house too."""
    missing = []
    if python("habitat") is None:
        missing.append("the Habitat simulator: the `habitat` conda env (simulation/README.md, sections 3-6)")
    if python("brain") is None:
        missing.append("the drone's brain: the `brain` conda env (bash setup/setup_brain.sh)")
    if python("splat") is None:
        missing.append("the 3D scan maker: the `splat` conda env, NVIDIA GPU (bash setup/setup_splat.sh)")
    # A whole scan keeps 5-15 GB of working files (its pictures alone, laid
    # out for the 3D training, are ~4 GB for a big house); a full disk stops
    # the training with no word of why.
    folder = RUNS if RUNS.exists() else RUNS.parent
    free = shutil.disk_usage(folder).free / 1e9 if folder.exists() else 0.0
    if free < 20:
        missing.append(f"free disk space: {free:.0f} GB free where scans work ({RUNS}), 20 GB needed "
                       "(set DELTA_RUNS to a folder on a bigger disk)")
    if not (HSSD / "scenes-uncluttered").is_dir():
        missing.append(f"the HSSD houses (~17 GB) in {HSSD} (simulation/README.md, section 7)")
    elif scene and not (HSSD / "scenes-uncluttered" / f"{scene}.scene_instance.json").exists():
        missing.append(f"HSSD house {scene} in {HSSD}/scenes-uncluttered")
    return missing


if __name__ == "__main__":   # for the shell scripts: KEY=VALUE lines
    print(f"SIM={SIM}\nRUNS={RUNS}\nCONDA={CONDA}")
