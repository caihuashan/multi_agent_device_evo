"""Keep task, inbox and tool/observation pairs intact; discard oldest closed pairs first."""
from dataclasses import dataclass
from .common import encode
from .backends import instruction


class Limit(Exception):
    pass


@dataclass(frozen=True)
class Limits:
    budget: int = 200000
    root_reserve: int = 16000
    window: int = 32768
    output: int = 1600
    turns: int = 8
    tools: int = 12
    seconds: float = 90


def units(value):
    # Deliberately conservative UTF-8 byte allowance for unknown provider tokenizers.
    return len(encode(value).encode())


def build(base, pairs, limits):
    available = limits.window - limits.output - 128 - units(instruction(base["mode"]))
    context = {**base, "history": list(pairs), "omitted_pairs": 0}
    while units(context) > available and len(context["history"]) > 1:
        context["history"].pop(0)
        context["omitted_pairs"] += 1
    if units(context) > available:
        raise Limit("CONTEXT_OVERFLOW")
    return context


class Budget:
    """Serial scheduler: at most one outstanding model request per task."""

    def __init__(self, limits):
        self.limits, self.used, self.calls = limits, 0, 0

    def reserve(self, payload, root):
        bound = units(payload) + units(instruction(payload["mode"])) + self.limits.output + 128
        if self.used + bound + (0 if root else self.limits.root_reserve) > self.limits.budget:
            raise Limit("TEAM_BUDGET")
        self.calls += 1
        self.used += bound
        return bound

    def settle(self, reserved, actual):
        if actual is not None:
            self.used += actual - reserved
        if self.used > self.limits.budget:
            raise Limit("TEAM_BUDGET")
