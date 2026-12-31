#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Adapted from alesha-pro/Tundra bench/quality_metrics.py, ae38e0d2c5fcbb6c278d7880aea4a0acafd00738.
# Copyright (c) 2026 Niko1221 and the Strata contributors
# Copyright (c) 2026 Alexey Fateev (alesha-pro)
# See ../LICENSE for the MIT permission notice.
"""Compare aligned raw little-endian float32 logit dumps and print JSON."""

import argparse
import heapq
import json
import math
import os
import sys
from array import array
from statistics import fmean


def read_row(stream, width, index):
    data = stream.read(width)
    if len(data) != width:
        raise ValueError(f"{stream.name} truncated at row {index}")
    return data


def decode(data, name, index):
    row = array("f", data)
    if sys.byteorder != "little":
        row.byteswap()
    if not all(map(math.isfinite, row)):
        raise ValueError(f"{name} has a non-finite logit at row {index}")
    return row


def log_softmax(row):
    # Shift first so a large common offset cannot swallow the log normalizer.
    top = max(row)
    shifted = [x - top for x in row]
    norm = math.log(math.fsum(map(math.exp, shifted)))
    return [x - norm for x in shifted]


def score(ref, cand, index):
    lp, lq = log_softmax(ref), log_softmax(cand)
    p = list(map(math.exp, lp))
    tv = 0.5 * math.fsum(abs(x - math.exp(y)) for x, y in zip(p, lq))
    kl = math.fsum(x * (a - b) for x, a, b in zip(p, lp, lq))
    top, second = heapq.nlargest(2, ref)
    return dict(row=index, tv=min(1., tv), kld=max(0., kl),
                ref_argmax=ref.index(top), cand_argmax=cand.index(max(cand)),
                ref_margin=top - second, ref_top_p=math.exp(max(lp)),
                max_abs_logit_diff=max(abs(a - b) for a, b in zip(ref, cand)))


def compare(ref, cand, vocab, expected):
    width = vocab * 4
    rows, remainder = divmod(os.fstat(ref.fileno()).st_size, width)
    if not rows or remainder:
        raise ValueError(f"{ref.name} is empty or has a partial row (vocab={vocab})")
    if os.fstat(cand.fileno()).st_size != rows * width:
        raise ValueError(f"{cand.name} must also contain {rows} complete rows (vocab={vocab})")
    if expected is not None and rows != expected:
        raise ValueError(f"expected {expected} rows, found {rows}")

    tv, kl = [], []
    first = worst = None
    different = flips = confident = p90 = 0
    for i in range(rows):
        a, b = read_row(ref, width, i), read_row(cand, width, i)
        r = decode(a, ref.name, i)
        if a == b:
            tv.append(0.)
            kl.append(0.)
            continue
        row = score(r, decode(b, cand.name, i), i)
        different += 1
        tv.append(row["tv"])
        kl.append(row["kld"])
        if first is None:
            first = row
        if worst is None or row["tv"] > worst["tv"]:
            worst = row
        if row["ref_argmax"] != row["cand_argmax"]:
            flips += 1
            confident += row["ref_margin"] >= 1
            p90 += row["ref_top_p"] >= 0.90
    if ref.read(1) or cand.read(1):
        raise ValueError("dump grew during comparison")

    tv.sort(reverse=True)
    return dict(rows=rows, vocab=vocab, different_rows=different, first_difference=first,
                worst_tv=worst, tv_mean=fmean(tv), tv_max=tv[0], kld_mean=fmean(kl),
                cvar1=fmean(tv[:(rows + 99) // 100]), cvar10=fmean(tv[:(rows + 9) // 10]),
                flips=flips, argmax_agreement=(rows - flips) / rows,
                confident_flips=confident, confident_flips_p90=p90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ref", required=True, help="reference dump")
    parser.add_argument("--cand", required=True, help="candidate dump from the same inputs")
    parser.add_argument("--vocab", type=int, default=202048, help="scores per row (Muse default 202048)")
    parser.add_argument("--expect-rows", type=int, help="check full length including warm-ups")
    parser.add_argument("--require-identical", action="store_true", help="fail on any byte difference")
    metrics = ("tv_mean", "cvar1", "cvar10", "kld_mean", "flips", "confident_flips")
    for key in metrics:
        parser.add_argument("--max-" + key.replace("_", "-"), dest=key, metavar="N",
                            type=int if key.endswith("flips") else float,
                            help=f"fail if {key} exceeds N")
    args = parser.parse_args()
    if args.vocab < 2:
        parser.error("--vocab must be at least 2")
    limits = {key: vars(args)[key] for key in metrics if vars(args)[key] is not None}
    if any(x < 0 or (isinstance(x, float) and not math.isfinite(x)) for x in limits.values()):
        parser.error("limits must be finite and nonnegative")
    if args.require_identical:
        limits["different_rows"] = 0
    try:
        with open(args.ref, "rb") as ref, open(args.cand, "rb") as cand:
            report = compare(ref, cand, args.vocab, args.expect_rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report["limits"] = limits
    report["failed"] = [key for key, limit in limits.items() if report[key] > limit]
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(bool(report["failed"]))


if __name__ == "__main__":
    sys.exit(main())
