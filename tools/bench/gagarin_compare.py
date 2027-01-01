"""Compare complete local Gagarin runs, ordered A1 B1 [A2 B2 ...]. Never execute answers."""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .gagarin_results import load_run, load_runs, totals, window
else:
    # Also support runpy.run_path and file-based imports outside the project.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gagarin_results import load_run, load_runs, totals, window


def summary(a, b):
    left, right = totals(a), totals(b)
    delta = {key: round(100 * (right[key] / left[key] - 1), 3)
             for key in ("prefill_tok_s", "generation_tok_s", "wall_s", "gpu_peak_mib") if key in left}
    return dict(A=left, B=right, delta_pct=delta)


def compare(paths):
    if not paths or len(paths) % 2:
        raise ValueError("supply pairs of directories A1 B1 [A2 B2 ...]")
    profile, runs = load_runs(paths)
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
    return dict(**profile, pairs=pairs, totals=totals_ab)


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
