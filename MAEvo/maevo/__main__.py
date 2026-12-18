import argparse
import json
import sys
from pathlib import Path
from .common import save
from .tools import validate_views
from .bench import RULE, grade
from .dag import validate
from datetime import datetime
from .context import Limits
from .backends import Remote, ServiceError
from .local import Local
from .report import inspect
from .evolve import Experiment


def main():
    p = argparse.ArgumentParser(description="MAEvo independent graph evolution")
    p.add_argument("--backend", choices=["local", "openai", "anthropic"], default="local")
    p.add_argument("--team", type=Path, help="Frozen team.json to run on one task")
    p.add_argument("--task", type=Path, help="JSON rows file to run with --team")
    p.add_argument("--model", help="Required for remote backends")
    p.add_argument(
        "--jobs", type=int, choices=range(1, 17), default=1, help="Concurrent independent tasks"
    )
    p.add_argument("--out", default="runs/" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    for name, n in dict(
        rounds=5, train=20, selection=20, test=40, seed=42, budget=200000, window=32768
    ).items():
        p.add_argument("--" + name, type=int, default=n)
    a = p.parse_args()
    if bool(a.team) != bool(a.task):
        p.error("--team and --task are used together")
    if a.backend != "local" and not a.model:
        p.error("set --model explicitly for network use")
    if min(a.rounds, a.train, a.selection, a.test) < 1 or a.budget < 5000 or a.window < 3000:
        p.error("invalid size, budget or window")
    try:
        backend = Local() if a.backend == "local" else Remote(a.backend, a.model)
        limits = Limits(budget=a.budget, window=a.window, root_reserve=min(a.budget // 4, 16000))
        run = Experiment(a.out, backend, limits, a.jobs)
        if a.team:
            team = validate(json.loads(a.team.read_text(encoding="utf8")))
            raw = json.loads(a.task.read_text(encoding="utf8"))
            if (
                not isinstance(raw, dict)
                or not isinstance(raw.get("rows"), list)
                or not all(
                    isinstance(row, list) and len(row) == 2 and all(isinstance(x, str) for x in row)
                    for row in raw["rows"]
                )
            ):
                raise ValueError("rows must be an array of [status,id] string pairs")
            if a.backend == "local" and team["nodes"]:
                from .local import pipeline, stages, OPS

                try:
                    groups = stages(team)
                    if pipeline(groups) != team or any(op not in OPS for g in groups for op in g):
                        raise ValueError("unsupported")
                except (KeyError, ValueError, IndexError):
                    raise ValueError(
                        "use a local frozen graph or select a remote backend"
                    ) from None
            task = {"prompt": RULE, "rows": raw["rows"]}
            if "views" in raw:
                task["views"] = validate_views(raw["views"])
            run.archive(team, True)
            rt, result, status = run.solve(team, task, "solve")
            run.account(rt)
            report = dict(result=result, status=status, usage=run.total, passed=grade(task, result))
            save(run.path / "answer.json", report)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["passed"] else 1
        report = run.run(a.rounds, a.train, a.selection, a.test, a.seed)
    except (ServiceError, ValueError, ImportError, FileExistsError) as exc:
        print(f"MAEvo stopped: {exc}", file=sys.stderr)
        return 1
    print(inspect(a.out))
    print(json.dumps(report, indent=2))
    print("Saved", a.out)


if __name__ == "__main__":
    sys.exit(main())
