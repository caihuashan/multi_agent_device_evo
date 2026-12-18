"""Frozen human-authored guidance for native DSH proposal generation."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


GENERAL_C5_PATH = Path(__file__).with_name("general_c5.txt")


def _decode(raw, legacy):
    if not legacy:
        prompt = raw.decode("utf-8")
        if not prompt.strip():
            raise ValueError("C5 prompt is empty")
        return prompt, "*"
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") != "dualevo.expert-prior/v1":
        raise ValueError("Expected a dualevo.expert-prior/v1 expert prior")
    if not isinstance(data.get("domain"), str) or not data["domain"].strip():
        raise ValueError("Expected an expert prior domain or '*'")
    if not isinstance(data.get("entries"), list) or not data["entries"]:
        raise ValueError("Expected a nonempty list of expert prior entries")
    ids = set()
    for entry in data["entries"]:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(k), str) or not entry[k].strip()
            for k in ("id", "when", "action", "skip_when")
        ):
            raise ValueError("Each expert prior entry needs id, when, action and skip_when")
        if entry["id"] in ids:
            raise ValueError(f"Duplicate expert prior ID: {entry['id']}")
        ids.add(entry["id"])
    # Preserve the conditions and exceptions of archived structured checklists.
    text = "\n".join(f"Apply when: {e['when']} {e['action']} Skip when: {e['skip_when']}" for e in data["entries"])
    return text, data["domain"]


def freeze_prior(source, home):
    plain, old = home / "expert_prior.txt", home / "expert_prior.json"
    if source is None:
        if plain.exists() or old.exists():
            raise ValueError("This experiment already uses a C5 expert prior")
        return None
    path = Path(source)
    raw = path.read_bytes()
    legacy = path.suffix.lower() == ".json"
    text, domain = _decode(raw, legacy)
    snapshot = old if legacy else plain
    other = plain if legacy else old
    if other.exists():
        raise ValueError("C5 prompt format differs from the experiment's frozen copy")
    if not snapshot.exists():
        if any(home.glob("round_*.json")):
            raise ValueError("Start a new experiment to add a C5 prior to an existing run")
        with NamedTemporaryFile(dir=home) as temp:
            temp.write(raw)
            temp.flush()
            try:
                os.link(temp.name, snapshot)
            except FileExistsError:
                pass
    if snapshot.read_bytes() != raw:
        raise ValueError("C5 expert prior differs from the experiment's frozen copy")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "domain": domain, "text": text}


def frozen_prompt(home, digest):
    path = home / "expert_prior.txt"
    if not path.exists():
        path = home / "expert_prior.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("C5 prompt does not match the recorded SHA-256")
    return _decode(raw, path.suffix == ".json")[0]
