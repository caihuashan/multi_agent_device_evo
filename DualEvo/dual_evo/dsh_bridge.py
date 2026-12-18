"""Resolve the memory implementation from the same dsh_complex checkout as the runtime."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from threading import RLock


def default_dsh_complex_repo() -> Path:
    if os.environ.get("DSH_COMPLEX_REPO"):
        return Path(os.environ["DSH_COMPLEX_REPO"])
    # A deployed experiment has source/{DualEvo,dsh_complex}. Development checkouts
    # may live under parallel harness_evo_variant/ and harness_v/ directories.
    parent = Path(__file__).resolve().parents[2]
    sibling = parent / "dsh_complex"
    return sibling if (sibling / "dsh_memory/__init__.py").is_file() else parent.parent / "harness_v/dsh_complex"


def require_dsh_complex(repo: Path) -> Path:
    repo = Path(repo).resolve()
    required = ("lib/hooks.mjs", "modules/induction.mjs", "modules/stream_memory.mjs", "dsh_memory/__init__.py")
    missing = [name for name in required if not (repo / name).is_file()]
    if missing:
        raise ValueError(f"Set DSH_COMPLEX_REPO to the matching dsh_complex checkout. Missing in {repo}: {missing}")
    return repo


_lock = RLock()


def load_memory(repo=None):
    """Import a checkout as an isolated package without changing sys.path or process settings."""
    root = require_dsh_complex(repo or default_dsh_complex_repo())
    name = "_dsh_memory_" + hashlib.sha256(os.fsencode(root)).hexdigest()[:20]
    with _lock:
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, root / "dsh_memory/__init__.py")
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
        except BaseException:
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    sys.modules.pop(key, None)
            raise
        return package
