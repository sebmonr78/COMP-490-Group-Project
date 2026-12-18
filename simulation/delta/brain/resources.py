"""What the brain costs: the memory and CPU of its processes, and the size of
what it keeps -- for the window's resources box.

CPU is in % of one core, as `top` shows it: 250% is two and a half cores
busy. Memory is what each process really holds in RAM (its resident set).
"""

import psutil


class Usage:
    """Processes by name, measured each time `measure` is called."""

    def __init__(self):
        self._processes = {}

    def measure(self, pids):
        """{name: {"mb", "cpu"}} for {name: pid}; a pid that is gone is left out.

        CPU is the average since the last call -- so the first call for a
        process reads 0.
        """
        out = {}

        for name, pid in pids.items():
            if pid is None:
                continue

            try:
                process = self._processes.get(pid)

                if process is None:
                    process = self._processes[pid] = psutil.Process(pid)

                with process.oneshot():
                    out[name] = {
                        "mb": round(process.memory_info().rss / 1e6),
                        "cpu": round(process.cpu_percent(None)),
                    }
            except psutil.Error:
                self._processes.pop(pid, None)

        return out


class Threads:
    """The brain's own threads by name: % of one core each since the last
    call, and "workers" for the rest -- OpenCV's and the BLAS's, which do
    the stereo matching and the solving for whichever loop asked. For
    finding which loop the CPU goes to, where the process's total cannot
    say."""

    def __init__(self):
        self._process = psutil.Process()
        self._last = None

    def measure(self, names):
        """{name: cpu %} for {name: native thread id}, plus "workers"."""
        now = {t.id: t.user_time + t.system_time for t in self._process.threads()}
        stamp = psutil.cpu_times()
        clock = sum(stamp) / psutil.cpu_count()
        out = {}

        if self._last is not None and clock > self._last[1]:
            before, then = self._last
            used = {tid: (cpu - before.get(tid, 0.0)) / (clock - then) * 100.0 for tid, cpu in now.items()}
            named = {tid: name for name, tid in names.items()}
            out = {name: round(used.get(tid, 0.0)) for tid, name in named.items()}
            out["workers"] = round(sum(v for tid, v in used.items() if tid not in named))

        self._last = (now, clock)
        return out


def megabytes(*arrays):
    """Bytes held by some NumPy arrays (None is nothing), in MB."""
    return sum(a.nbytes for a in arrays if a is not None) / 1e6
