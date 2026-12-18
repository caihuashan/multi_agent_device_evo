"""Per-task, write-once JSON objects; references are not access rights."""
import hashlib
import json
from .common import encode, save, digest


class Store:
    def __init__(self, path, run):
        self.path, self.run = path, run
        self.index = {}
        self.active = {}
        self.grants = {}

    def stage(self, owner, stage, name, content):
        if (
            stage not in ("final", "intermediate")
            or not isinstance(name, str)
            or not name.isidentifier()
        ):
            raise ValueError("bad artifact name or stage")
        if not isinstance(content, (list, str, dict)):
            raise ValueError("artifact must be a JSON array, object or string")
        raw = encode(content).encode()
        if len(raw) > 65536:
            raise ValueError("artifact too large")
        checksum = hashlib.sha256(raw).hexdigest()
        ref = digest([self.run, owner, stage, name, checksum])
        info = dict(ref=ref, bytes=len(raw), media_type="application/json")
        self.path.mkdir(parents=True, exist_ok=True)
        if ref not in self.index:
            with (self.path / ref).open("xb") as f:
                f.write(raw)
            self.index[ref] = dict(owner=owner, stage=stage, name=name, sha256=checksum)
        return info

    def commit(self, owner, manifest, partial=False):
        node = owner.split("/")[0]
        if node in self.active:
            raise ValueError("producer already committed")
        allowed = ("intermediate",) if partial else ("intermediate", "final")
        published = {}
        for stage in allowed:
            for name, item in manifest[stage].items():
                ref = item["ref"]
                m = self.index[ref]
                if (m["owner"], m["stage"], m["name"]) != (owner, stage, name):
                    raise ValueError("invalid ownership")
                self._verify(ref)
                published[ref] = m
        if published:
            save(self.path / (node + ".json"), dict(run=self.run, attempt=owner, objects=published))
        self.active[node] = set(published)

    def grant(self, reader, inbox):
        granted = set()
        for node, packet in inbox.items():
            for stage in ("intermediate", "final"):
                for name, item in packet.get(stage, {}).items():
                    ref = item["ref"]
                    if ref not in self.active.get(node, set()):
                        raise ValueError("unpublished artifact")
                    meta = self.index[ref]
                    if (meta["stage"], meta["name"]) != (stage, name):
                        raise ValueError("invalid slot")
                    granted.add(ref)
        self.grants[reader] = granted

    def _verify(self, ref):
        raw = (self.path / ref).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.index[ref]["sha256"]:
            raise ValueError("artifact integrity error")
        return raw.decode()

    def read(self, reader, ref, offset=0, limit=4096):
        if not isinstance(ref, str) or ref not in self.grants.get(reader, ()):
            raise ValueError("no artifact grant")
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 4096
        ):
            raise ValueError("invalid read range")
        data = self._verify(ref)
        end = offset + limit
        return dict(
            ref=ref, text=data[offset:end], total=len(data), next=end if end < len(data) else None
        )
