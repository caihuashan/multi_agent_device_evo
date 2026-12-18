"""Synthetic, disjoint user-log tasks. The grader is outside every backend."""
import random

RULE = (
    "Return unique user IDs for events with status exactly OK. Strip leading and "
    "trailing spaces, ignore case (use lowercase), and exclude blank or '-' IDs. "
    "Submit the sorted unique IDs and count. No external data."
)


def dataset(seed, split, size):
    rng = random.Random(f"{seed}/{split}")
    tasks = []
    for i in range(size):
        users = [f"u{n}" for n in rng.sample(range(10000, 99999), 4)]
        a, b, c, d = users
        rows = [["OK", a], ["OK", b], ["OK", a], ["ERROR", d]]
        # Include both isolated failure modes and combinations in each split.
        flags = (i + 1) % 8
        rows += [["OK", c.upper() if flags & 1 else c]]
        if flags & 2:
            rows.append(["OK", " " + b + " "])
        if flags & 4:
            rows.append(["OK", rng.choice(["", "-"])])
        if rng.random() < 0.4:
            rows.append(["OK", d])
        rng.shuffle(rows)
        tasks.append({"id": f"{split}-{i:03}", "prompt": RULE, "rows": rows})
    return tasks


def grade(task, result):
    expected = sorted(
        {
            uid.strip().lower()
            for status, uid in task["rows"]
            if status == "OK" and uid.strip() not in {"", "-"}
        }
    )
    return (
        result.get("status") == "SUCCESS"
        and result["fields"].get("ids") == expected
        and result["fields"].get("count") == len(expected)
    )
