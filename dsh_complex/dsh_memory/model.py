"""Transport interface shared by delta interpretation and Wiki synthesis."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Analyzer:
    model: str
    complete: Callable[[str, dict, int], dict]


def ask(analyzer, instruction, payload, tokens):
    if not callable(getattr(analyzer, "complete", None)):
        raise TypeError("Expected an Analyzer with a JSON completion callback")
    return analyzer.complete(instruction, payload, tokens)
