"""Validation and per-experiment caching. No feedback or fitted parameters."""
import hashlib
import json
import os
import re
from tempfile import NamedTemporaryFile

from ..model import ask

WEIGHTS = dict(roles=5, goals=15, observations=15, operations=15, failures=25, acceptance=25)
SIGNATURE = """Use a domain-neutral signature with all six arrays roles, goals, observations, operations,
failures and acceptance. Each contains 1-5 lowercase tags of 2-4 words joined by underscores.
Use consistent names for the same mechanisms. Exclude entities, packages, formats, commands and IDs."""
ERRORS = (KeyError, ValueError, TypeError, IndexError, OSError, RuntimeError, AttributeError)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def text(value, limit=300):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return " ".join(value.split())[:limit]


def signature(raw):
    result = {}
    for axis in WEIGHTS:
        tags = raw[axis]
        if not isinstance(tags, list) or not 1 <= len(tags) <= 5:
            raise ValueError("Invalid signature")
        for tag in tags:
            if (not re.fullmatch(r"[a-z]+(?:_[a-z]+){1,3}", tag)
                    or len(tag) > 64 or set(tag.split("_")) & {
                        "pandas", "python", "numpy", "sqlite", "csv", "excel", "json", "pytest",
                        "bash", "django", "openpyxl", "github", "swebench", "scienceagentbench"}):
                raise ValueError("Non-abstract tag")
        result[axis] = sorted(set(tags))
    return result


class Cache:
    def __init__(self, home, analyzer, audit):
        self.root = home / "retrieval_cache"
        self.root.mkdir(parents=True, exist_ok=True)
        self.analyzer = analyzer
        self.audit = audit

    def get(self, key, compute, validate):
        path = self.root / (digest(key) + ".json")
        if path.is_file():
            try:
                data = validate(json.loads(path.read_text(encoding="utf-8")))
                self.audit["cache_hits"] += 1
                return data
            except ERRORS:
                pass
        if compute is None:  # Lookup only, e.g. a previously recovered R1 batch.
            return None
        raw = compute()
        data = validate(raw)
        with NamedTemporaryFile(dir=self.root, mode="w", encoding="utf-8", delete=False) as fp:
            json.dump(raw, fp, ensure_ascii=False)
        os.replace(fp.name, path)
        return data

    def model(self, prompt, payload, limit, validate):
        def call():
            self.audit["analyzer_calls"] += 1
            return ask(self.analyzer, prompt, payload, limit)
        return self.get(["analysis/v1", self.analyzer.model, prompt, payload, limit], call, validate)
