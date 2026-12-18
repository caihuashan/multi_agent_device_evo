"""Serialization, stable identities and append-only records."""
import hashlib
import json
from pathlib import Path


def encode(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()[:20]


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    temp.replace(path)


def append(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        print(encode(data), file=f)
