"""Whitelisted deterministic projections of the task input, without grading access."""


def validate_views(views):
    if not isinstance(views, dict):
        raise ValueError("views must be a dictionary")
    for name, v in views.items():
        if (
            not isinstance(name, str)
            or not isinstance(v, dict)
            or set(v) != {"where", "values", "select"}
        ):
            raise ValueError("bad view shape")
        if (
            v["where"] not in ("status", "id")
            or v["select"] not in ("status", "id", "row")
            or not isinstance(v["values"], list)
            or not all(isinstance(x, str) for x in v["values"])
        ):
            raise ValueError("bad view arguments")
    return views


def project_rows(task, name):
    views = validate_views(task.get("views", {}))
    if not isinstance(name, str) or name not in views:
        raise ValueError("unknown task view")
    view = views[name]
    col = {"status": 0, "id": 1}
    return [
        row if view["select"] == "row" else row[col[view["select"]]]
        for row in task["rows"]
        if row[col[view["where"]]] in view["values"]
    ]
