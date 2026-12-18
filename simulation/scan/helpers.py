"""Start the depth and detection helpers in their own envs, and talk to them."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import pipe_proto as proto                                   # noqa: E402
from where import CONDA                                       # noqa: E402

ENVS = CONDA / "envs"


class Helper:
    def __init__(self, name, env, script, args, log_dir):
        self.name = name
        self.log = open(Path(log_dir) / f"helper_{name}.log", "w")
        self.process = subprocess.Popen([str(ENVS / env / "bin" / "python"), "-u", str(HERE / script), *map(str, args)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        cwd=str(HERE))
        started = time.time()
        ready = proto.receive(self.process.stdout)
        print(f"helper {name} ready ({time.time() - started:.0f} s): {ready}", flush=True)
        self.time = 0.0
        self.calls = 0

    def ask(self, arrays):
        proto.send_arrays(self.process.stdin, arrays)
        self._asked = time.time()

    def answer(self):
        found = proto.receive(self.process.stdout)
        self.time += time.time() - self._asked
        self.calls += 1
        return found

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=20)
        except Exception:
            self.process.kill()
