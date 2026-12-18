"""Coordinate one low-priority stream reader with the formal memory pass."""
try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def marker(home, number):
    return home / f".task-prefetch-{number}.stop"


def eof_marker(home, number):
    return home / f".task-prefetch-{number}.eof"


def worker(reader, induction, home, files):
    # The lock is inherited by Node, so it also releases on a worker crash.
    with (home / f".task-prefetch-{len(files)}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if marker(home, len(files)).exists():
            return
        os.set_inheritable(lock.fileno(), True)
        request = {"files": files, "home": str(home), "prefetch": True}
        with tempfile.TemporaryFile() as payload:
            payload.write(json.dumps(request).encode())
            payload.seek(0)
            os.dup2(payload.fileno(), 0)
            os.execvp("node", ["node", reader, induction])


def drain(home, number):
    if fcntl is None:
        return
    eof_marker(home, number).touch()
    with (home / f".task-prefetch-{number}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)


@contextmanager
def prefetch_stream(memory, path):
    files = [*memory.files, str(path)]
    if not files or fcntl is None:
        yield
        return
    number = len(files)
    marker(memory.home, number).unlink(missing_ok=True)
    eof_marker(memory.home, number).unlink(missing_ok=True)
    reader = Path(__file__).resolve().parents[1] / "modules" / "stream_memory.mjs"
    args = [sys.executable, "-I", __file__, "run", str(reader), str(memory.reader), str(memory.home), *files]
    with (memory.home / f"task-prefetch-{number}.log").open("a") as log:
        child = subprocess.Popen(args, env=memory.env, stdout=log, stderr=log)
        completed_cleanly = False
        try:
            yield
            completed_cleanly = True
        finally:
            if completed_cleanly:
                eof_marker(memory.home, number).touch()
            else:
                marker(memory.home, number).touch()
            child.wait()


if __name__ == "__main__":
    if sys.argv[1] == "drain":
        drain(Path(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "run":
        worker(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5:])
    else:
        raise ValueError("Expected run or drain")
