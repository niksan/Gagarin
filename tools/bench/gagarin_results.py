"""Validated local measurements shared by Gagarin reports and comparisons."""
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from . import gagarin_cases as cases, gagarin_metrics as metrics, gagarin_window as window
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gagarin_cases as cases
    import gagarin_metrics as metrics
    import gagarin_window as window


def settings(row):
    """Match the actual request against the pinned profile, including the absence of limits."""
    model = next((key for key, name in cases.MODELS.items() if name == row["model"]), None)
    if not model:
        raise ValueError("unknown model")
    expected = cases.parameters(model)
    # JSON booleans and numbers must stay distinct (False == 0 in Python).
    if metrics.fingerprint(row["parameters"]) != metrics.fingerprint(expected):
        raise ValueError("request parameters differ from the benchmark profile")
    gpu = row.get("gpu")
    if gpu is not None and (type(gpu) is not int or gpu < 0):
        raise ValueError("invalid GPU index")
    ctx = row.get("window")
    if ctx is not None and (type(ctx) is not int or ctx < 1):
        raise ValueError("invalid context window")
    return dict(model=row["model"], suite=row["suite"], window=ctx, gpu=gpu, parameters=expected)


def read_case(row, raw, grades):
    measured = metrics.measurement(row)
    if not isinstance(row["content"], str):
        raise ValueError("invalid answer text")
    visible = metrics.fingerprint(row["content"])
    if row.get("content_sha256", visible) != visible:
        raise ValueError("visible answer fingerprint mismatch")
    message = row.get("message_sha256")  # Older runs discarded reasoning without hashing it.
    if not re.fullmatch("[0-9a-f]{64}", row["messages_sha256"]):
        raise ValueError("invalid prompt SHA-256")
    if message is not None and not re.fullmatch("[0-9a-f]{64}", message):
        raise ValueError("invalid message SHA-256")
    passed = None
    if row["suite"] == "window":
        if row["window"] not in window.WINDOWS:
            raise ValueError("unknown window size")
        passed, full = window.check(row, row["window"])
        if not full:
            raise ValueError("input outside the near-window range")
    elif grades is not None:
        grade = grades[row["id"]]
        passed = grade["passed"]
        if type(passed) is not bool or grade["sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("invalid or stale grades.json")
    think = row.get("think")
    if think is not None and (type(think) is not int or think < 0):
        raise ValueError("invalid reasoning token count")
    memory = {key: row.get(key) for key in ("gpu_peak_mib", "gpu_samples")}
    if row.get("gpu") is not None:
        if any(type(n) is not int or n < 1 for n in memory.values()):
            raise ValueError("missing or invalid GPU samples")
        measured.update(memory)
    elif any(n is not None for n in memory.values()):
        raise ValueError("GPU samples without a device index")
    # measurement() requires explicit zero reuse and a completed response.
    return dict(**measured, prompt=row["messages_sha256"], content=visible, message=message,
                passed=passed, think=think, cached=0, finish=row["finish"])


def load_run(folder):
    report = folder / "grades.json"
    grades = None
    if report.exists():
        grades = json.loads(report.read_bytes())
        if not isinstance(grades, dict):
            raise ValueError(f"{report}: invalid grade report")
    profile = None
    rows = {}
    for file in sorted(folder.glob("*.json")):
        if file == report:
            continue
        try:
            raw = file.read_bytes()
            row = json.loads(raw)
            if row["id"] != file.stem:
                raise ValueError("wrong case ID")
            current = settings(row)
            if profile and current != profile:
                raise ValueError("inconsistent settings within one run")
            profile = current
            rows[file.stem] = read_case(row, raw, grades)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{file}: {exc}") from exc
    if not rows:
        raise ValueError(f"{folder}: no measurements")
    suite = profile["suite"]
    names = ["archive"] if suite == "window" else cases.CATALOG["suites"].get(suite, [])
    if set(names) != rows.keys():
        raise ValueError(f"{folder}: missing or unexpected cases for {suite}")
    if grades is not None and (suite == "window" or grades.keys() != rows.keys()):
        raise ValueError(f"{folder}: unexpected grade entries")
    return profile, {name: rows[name] for name in names}


def load_runs(paths, ctx=None):
    """Match complete runs of one suite by profile, messages and actual input size."""
    if not paths:
        raise ValueError("supply at least one result directory")
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("each run requires a distinct directory")
    first_profile, reference = load_run(paths[0])
    runs = [reference]
    for path in paths[1:]:
        profile, rows = load_run(path)
        if profile != first_profile:
            raise ValueError(f"{path}: different model, suite, window or GPU sampling")
        for name, row in rows.items():
            if (row["prompt"], row["n"]) != (reference[name]["prompt"], reference[name]["n"]):
                raise ValueError(f"{path}/{name}: different input messages or token count")
        runs.append(rows)
    if ctx is not None:
        if first_profile["window"] not in (None, ctx):
            raise ValueError("--ctx differs from the saved window")
        first_profile["window"] = ctx
    capacity = first_profile["window"]
    if capacity is not None:
        for run in runs:
            for name, row in run.items():
                if row["n"] + row["out"] > capacity:
                    raise ValueError(f"{name}: prompt and completion exceed the context window")
    return first_profile, runs


def speeds(row):
    """Apply the same timer convention to one case or to pooled counts and times."""
    return dict(prefill_tok_s=row["n"] / row["pp_s"], generation_tok_s=row["timed"] / row["tg_s"])


def totals(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("no measurements")
    total = {key: sum(r[key] for r in rows) for key in ("n", "out", "timed", "pp_s", "tg_s", "wall_s")}
    grades = [r["passed"] for r in rows if r["passed"] is not None]
    total.update(requests=len(rows), graded=len(grades), passed=sum(grades) if grades else None, **speeds(total))
    if "gpu_peak_mib" in rows[0]:
        total["gpu_peak_mib"] = max(r["gpu_peak_mib"] for r in rows)
        total["gpu_samples"] = sum(r["gpu_samples"] for r in rows)
    return total
