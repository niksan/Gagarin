"""Summarize one Gagarin suite and its repeats from local result directories."""
import argparse
import csv
import json
from pathlib import Path
import sys

if __package__:
    from . import gagarin_results as results
    from .gagarin_metrics import parse_context
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gagarin_results as results
    from gagarin_metrics import parse_context


# Keep the published RTX 3090 columns first. Only these metrics can leave the result directory.
COUNTERS = ("n", "out", "think", "cached", "pp_s", "tg_s", "timed", "wall_s", "finish", "passed")
MEMORY = ("gpu_peak_mib", "gpu_samples")
SAMPLING = ("temperature", "top_k", "top_p", "min_p", "seed")
COLUMNS = ("window", "series", "run", "case", "effort", *SAMPLING, *COUNTERS,
           "model", "prefill_tok_s", "generation_tok_s", "gpu", *MEMORY)


def report(paths, ctx=None):
    profile, runs = results.load_runs(paths, ctx)
    rows = []
    for index, run in enumerate(runs, 1):
        for name, row in run.items():
            fields = {k: row[k] for k in COUNTERS + MEMORY if k in row}
            rows.append(dict(run=index, case=name, **fields, **results.speeds(row)))
    return dict(**profile, totals=results.totals(rows), cases=rows)


def write_csv(data, file):
    ctx = data["window"]
    if ctx and ctx % 1024 == 0:
        ctx = f"{ctx // 1024}K"
    params = data["parameters"]
    series = "archive" if data["suite"] == "window" else data["suite"]
    shared = dict(window=ctx, series=series, model=data["model"], gpu=data["gpu"],
                  effort=params["reasoning_effort"], **{k: params.get(k) for k in SAMPLING})
    writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(shared | row for row in data["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, metavar="DIR")
    parser.add_argument("--ctx", type=parse_context, help="label the configured window, e.g. 512k")
    parser.add_argument("--csv", type=Path, help="also save per-request metrics in a new CSV file")
    args = parser.parse_args()
    try:
        data = report(args.paths, args.ctx)
        output = json.dumps(data, indent=2, allow_nan=False)
        if args.csv:
            with args.csv.open("x", encoding="utf-8", newline="") as file:
                write_csv(data, file)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
