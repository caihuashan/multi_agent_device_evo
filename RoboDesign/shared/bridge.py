"""File protocol shared by isolated Designer workspaces."""

import fcntl
import json
from pathlib import Path
import sys


WORK = Path('robot')
STATE = WORK/'state.json'
SUBMISSION = WORK/'submission.json'


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def serve(operate):
    with Path('.robot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            print(json.dumps(operate(sys.argv[1], json.load(sys.stdin)), allow_nan=False))
        except (ValueError, KeyError, TypeError, IndexError, SyntaxError, ArithmeticError, RecursionError) as error:
            sys.exit(str(error)[:500])
