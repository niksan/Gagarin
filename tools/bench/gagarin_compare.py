"""Compare complete local Gagarin runs, ordered A1 B1 [A2 B2 ...]. Never execute answers."""
import argparse
import sys
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import gagarin_cases as cases, gagarin_metrics as metrics, gagarin_window as window
else:
    # Also support runpy.run_path and file-based imports outside the project.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gagarin_cases as cases
    import gagarin_metrics as metrics
    import gagarin_window as window


def settings(row):
    """Match the actual request against the pinned profile, including the absence of limits."""
    model = next((key for key, name in cases.MODELS.items() if name == row["model"]), None)
    if not model:
        raise ValueError("unknown model")
    expected = cases.request(model, row["suite"], row["id"], [])
    del expected["messages"]
    # JSON booleans and numbers must stay distinct (False == 0 in Python).
    if metrics.fingerprint(row["parameters"]) != metrics.fingerprint(expected):
        raise ValueError("request parameters differ from the benchmark profile")
    gpu = row.get("gpu")
    if gpu is not None and (type(gpu) is not int or gpu < 0):
        raise ValueError("invalid GPU index")
    return dict(model=row["model"], suite=row["suite"], window=row.get("window"), gpu=gpu, parameters=expected)


def read_case(row, raw, grades):
    measured = metrics.measurement(row)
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
    if row.get("gpu") is not None:
        if any(type(row[key]) is not int or row[key] < 1 for key in ("gpu_peak_mib", "gpu_samples")):
            raise ValueError("missing GPU samples")
        measured["gpu_peak_mib"] = row["gpu_peak_mib"]
    return dict(**measured, prompt=row["messages_sha256"], content=visible, message=message, passed=passed)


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


def totals(rows):
    rows = list(rows)
    total = {key: sum(r[key] for r in rows) for key in ("n", "out", "timed", "pp_s", "tg_s", "wall_s")}
    grades = [r["passed"] for r in rows if r["passed"] is not None]
    total.update(requests=len(rows), graded=len(grades), passed=sum(grades) if grades else None,
                 prefill_tok_s=total["n"] / total["pp_s"], generation_tok_s=total["timed"] / total["tg_s"])
    if "gpu_peak_mib" in rows[0]:
        total["gpu_peak_mib"] = max(r["gpu_peak_mib"] for r in rows)
    return total


def summary(a, b):
    left, right = totals(a), totals(b)
    delta = {key: round(100 * (right[key] / left[key] - 1), 3)
             for key in ("prefill_tok_s", "generation_tok_s", "wall_s", "gpu_peak_mib") if key in left}
    return dict(A=left, B=right, delta_pct=delta)


def compare(paths):
    if not paths or len(paths) % 2:
        raise ValueError("supply pairs of directories A1 B1 [A2 B2 ...]")
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("each run requires a distinct directory")
    runs = []
    for path in paths:
        profile, rows = load_run(path)
        if runs:
            if profile != first_profile:
                raise ValueError(f"{path}: different model, suite, window or GPU sampling")
            for name, row in rows.items():
                reference = runs[0][name]
                if (row["prompt"], row["n"]) != (reference["prompt"], reference["n"]):
                    raise ValueError(f"{path}/{name}: different input messages or token count")
        else:
            first_profile = profile
        runs.append(rows)

    pairs = []
    for i in range(0, len(runs), 2):
        a, b = runs[i:i + 2]
        changed = {key: [k for k in a if None not in (a[k][key], b[k][key]) and a[k][key] != b[k][key]]
                   for key in ("content", "message", "out", "passed")}
        unknown = [k for k in a if not a[k]["message"] or not b[k]["message"]]
        pairs.append(dict(dirs=[str(p) for p in paths[i:i + 2]], changed=changed,
                          unknown_message=unknown, **summary(a.values(), b.values())))
    totals_ab = summary((row for run in runs[::2] for row in run.values()),
                        (row for run in runs[1::2] for row in run.values()))
    return dict(**first_profile, pairs=pairs, totals=totals_ab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, metavar="DIR")
    parser.add_argument("--require-identical", action="store_true",
                        help="fail if content, full message or output length differs or a message hash is missing")
    args = parser.parse_args()
    try:
        report = compare(args.paths)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_identical:
        return int(any(pair["unknown_message"] or any(pair["changed"][key] for key in ("content", "message", "out"))
                       for pair in report["pairs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
