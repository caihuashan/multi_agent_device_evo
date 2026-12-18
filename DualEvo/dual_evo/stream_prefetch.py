"""Compatibility entry point for existing evolution drivers."""


def prefetch_stream(memory, path):
    return memory.prefetch(path)
