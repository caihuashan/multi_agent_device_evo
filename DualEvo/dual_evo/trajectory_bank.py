"""Compatibility API for the trajectory archive in dsh_complex."""
from dual_evo.dsh_bridge import load_memory


def ingest_archive(bank, archive, *, dsh_repo=None):
    return load_memory(dsh_repo).ingest_archive(bank, archive)


def ingest_lines(bank, lines, source, *, dsh_repo=None):
    return load_memory(dsh_repo).ingest_lines(bank, lines, source)


def recall(bank, *, dsh_repo=None, **filters):
    return load_memory(dsh_repo).recall(bank, **filters)
