"""Offline trace audit and human-readable report. No model calls."""
import argparse
import json
from pathlib import Path
from .common import digest
from .dag import validate
from .evolve import prefer


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(folder):
    folder = Path(folder)
    report = load(folder / "report.json")
    history = lines(folder / "history.jsonl")
    current = report["initial"]

    def graph(key):
        team = validate(load(folder / "teams" / (key + ".json")))
        check(digest(team) == key, "invalid graph identity")
        return team

    def describe(team):
        return (
            " · ".join(e["source"] + " → " + e["target"] for e in team["edges"])
            or "、".join(team["nodes"])
            or "Root"
        )

    md = [
        "# MAEvo 实验记录",
        "",
        f"后端 `{report['backend']}`，模型 `{report['model']}`。",
        "每题按完整答案评分。相同通过数时选择总用量更低的团队。",
        "",
        "## 组织演化",
        "",
        f"**初代**　{describe(graph(current))}",
        "",
    ]
    for row in history:
        tag = f"g{row['round']:02}"
        check(row["parent"] == current, "lineage mismatch")
        review = folder / "traces" / (tag + "-review.jsonl")
        if review.exists():
            event = next(e for e in lines(review) if e["event"] == "graph")
            check(
                event["team_id"] == current and event["mode"] == "review", "wrong parent in review"
            )
        md += [f"### 第 {row['round']} 轮　" + ("采用" if row["accepted"] else "未采用"), ""]
        if "child" in row:
            a, b = row["before"], row["after"]
            check(row["accepted"] == (row["active"] and prefer(a, b)), "incorrect selection")
            child = graph(row["child"])
            if row["accepted"]:
                current = row["child"]
            md += [
                f"候选拓扑　{describe(child)}",
                "",
                f"选择集通过 {a['passed']}/{a['tasks']} → {b['passed']}/{b['tasks']}，"
                f"调用 {a['calls']} → {b['calls']}，用量 {a['tokens']} → {b['tokens']}。",
                "",
                f"[候选配置](teams/{row['child']}.json) · [父团队自改轨迹](traces/{tag}-review.jsonl)",
                "",
            ]
        md += [f"决策记录　{row['reason']}", ""]
    check(
        current
        == report["winner"]
        == load(folder / "current.json")["id"]
        == digest(load(folder / "frozen.json")),
        "frozen winner mismatch",
    )
    usage = lines(folder / "usage.jsonl")
    for k in ("tokens", "calls"):
        check(sum(r[k] for r in usage) == report["total"][k], "bad total")
    seen_test = False
    for row in usage:
        if row["run"].startswith("test-"):
            seen_test = True
        elif seen_test:
            raise ValueError("development after testing")
    records = lines(folder / "evaluations.jsonl")
    md += [
        "## 冻结后一次性留出评测",
        "",
        f"**采用版本**　{describe(graph(current))}",
        "",
        "| 系统 | 通过 | 调用次数 | 总用量 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("root", "seed", "winner"):
        result = report["held_out"][name]
        trials = [r for r in records if r["run"].startswith("test-" + name + "-")]
        check(
            len(trials) == result["tasks"] and sum(t["passed"] for t in trials) == result["passed"],
            "held-out record count mismatch",
        )
        md += [
            f"| {name} | {result['passed']}/{result['tasks']} | {result['calls']} | {result['tokens']} |"
        ]
    unit = (
        "本地规则后端按文本长度估算用量，不代表真实推理能力。"
        if report["backend"] == "local"
        else "用量为服务端报告的 token 数，未返回用量的请求按预留额度计。"
    )
    md += [
        "",
        unit + "本任务族只验证基本工作流，不能据此判断泛化效果。",
        "",
        f"开发阶段共 {report['development']['calls']} 次调用，用量 {report['development']['tokens']}。",
        "",
        "[完整记录](history.jsonl) · [冻结配置](frozen.json) · [题目级结果](evaluations.jsonl)",
        "",
    ]
    path = folder / "REPORT.md"
    path.write_text("\n".join(md), encoding="utf8")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Audit lineage, score totals and produce REPORT.md")
    cli.add_argument("folder")
    print(inspect(cli.parse_args().folder))
