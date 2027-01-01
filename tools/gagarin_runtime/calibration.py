"""Compare paired cold runs and cache a prefill width for one local setup."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile


_DIGEST = re.compile("[0-9a-f]{64}")
_TIMERS = ("pp_s", "tg_s", "wall_s")
_MAX_REGRESSION_PCT = 3


def _positive_int(value):
    return type(value) is int and value > 0


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _sum_times(rows):
    return {name: math.fsum(row[name] for row in rows) for name in _TIMERS}


def _measure(run):
    if not isinstance(run, list) or not run:
        raise ValueError("empty or missing run")
    cases = {}
    for row in run:
        if not isinstance(row, dict):
            raise ValueError("invalid row")
        name = row.get("case")
        if not isinstance(name, str) or not name or name in cases:
            raise ValueError("missing or duplicate case")
        if row.get("finish") != "stop" or row.get("passed") is not True:
            raise ValueError("unfinished or unverified answer")
        if type(row.get("cached")) is not int or row["cached"] != 0:
            raise ValueError("missing or nonzero cache count")
        if not all(_positive_int(row.get(key)) for key in ("n", "out")):
            raise ValueError("invalid token counts")
        for key in ("input_hash", "output_hash"):
            digest = row.get(key)
            if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                raise ValueError(f"invalid {key}")
        for key in _TIMERS:
            value = row.get(key)
            if not _finite(value) or value <= 0:
                raise ValueError(f"invalid {key}")
        cases[name] = (row["input_hash"], row["n"], row["output_hash"], row["out"])
    return list(cases.items()), _sum_times(run)


def _pct(ratio):
    value = 100 * (ratio - 1)
    if not math.isfinite(value):
        raise ValueError("invalid timing ratio")
    return round(value, 6)


def _summary(a, b):
    # Identical token counts cancel in both throughput ratios, including on
    # Muse where the first generated token is outside the generation timer.
    return dict(delta_pct=dict(prefill_tok_s=_pct(a["pp_s"] / b["pp_s"]),
                               generation_tok_s=_pct(a["tg_s"] / b["tg_s"]),
                               wall_s=_pct(b["wall_s"] / a["wall_s"])))


def _spread(runs):
    times = [run["pp_s"] for run in runs]
    return _pct(max(times) / min(times))


def _decision(pairs, totals, threshold):
    if not isinstance(pairs, list) or len(pairs) < 2 or not _finite(threshold) or threshold < 0:
        raise ValueError("invalid calibration report")
    checks = [result["delta_pct"] for result in [*pairs, totals]]
    if not all(_finite(d[key]) for d in checks for key in ("prefill_tok_s", "generation_tok_s", "wall_s")):
        raise ValueError("invalid timing delta")
    if any(d["prefill_tok_s"] <= threshold for d in checks):
        return "insufficient prefill gain"
    if any(d["generation_tok_s"] < -_MAX_REGRESSION_PCT for d in checks):
        return "generation regression"
    if any(d["wall_s"] > _MAX_REGRESSION_PCT for d in checks):
        return "wall time regression"
    return "faster"


def choose(control, candidate, *, min_gain=0.03) -> dict:
    """Pass [A1, A2, ...] and [B1, B2, ...] after measuring A1 B1 B2 A2.

    The caller controls run order and supplies hashes of the complete messages.
    An invalid experiment cannot recommend either width. A valid experiment
    keeps the control unless every pair and the pooled result pass all gates.
    """
    try:
        if not (isinstance(control, list) and isinstance(candidate, list)
                and len(control) == len(candidate) >= 2):
            raise ValueError("need at least two complete pairs")
        if not _finite(min_gain) or min_gain < 0:
            raise ValueError("invalid minimum gain")
        reference = None
        a, b = [], []
        for series, times in ((control, a), (candidate, b)):
            for run in series:
                cases, elapsed = _measure(run)
                if reference is not None and cases != reference:
                    raise ValueError("cases, inputs, messages or token counts differ")
                reference = cases
                times.append(elapsed)
        threshold = max(min_gain * 100, _spread(a), _spread(b))
        pairs = [_summary(left, right) for left, right in zip(a, b)]
        totals = _summary(_sum_times(a), _sum_times(b))
        reason = _decision(pairs, totals, threshold)
    except (ValueError, OverflowError) as exc:
        return dict(valid=False, accepted=False, reason=str(exc), pairs=[], totals={}, threshold_pct=None)

    return dict(valid=True, accepted=reason == "faster", reason=reason, pairs=pairs,
                totals=totals, threshold_pct=threshold)


def fingerprint(model, device_signature, context, files, settings) -> str:
    """Bind the policy version and launch settings to file identities without reading weights."""
    identities = []
    for file in files:
        path = Path(file).resolve(strict=True)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected a regular file")
        identities.append((str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    if not identities or not device_signature:
        raise ValueError("missing file or device identity")
    payload = ["prefill-v1", model, device_signature, context, sorted(identities), settings]
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _entry(directory, key):
    if not isinstance(key, str) or not _DIGEST.fullmatch(key):
        raise ValueError("invalid calibration key")
    path = Path(directory) / f"{key}.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("unexpected symlink in calibration cache")
    return path


def _payload(key, width):
    return json.dumps(dict(key=key, width=width)).encode("ascii")


def store(directory, key, width, report) -> bool:
    """Publish the caller's winning width (or control on a valid rejection)."""
    if not _positive_int(width) or not isinstance(report, dict) or report.get("valid") is not True:
        return False
    try:
        reason = _decision(report["pairs"], report["totals"], report["threshold_pct"])
        if report["accepted"] is not (reason == "faster") or report["reason"] != reason:
            return False
        path = _entry(directory, key)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            with tempfile.NamedTemporaryFile(dir=tmp, delete=False) as out:
                out.write(_payload(key, width))
            os.replace(out.name, path)
        return True
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def load(directory, key, allowed_widths) -> int | None:
    """Treat stale, malformed, missing or unreadable cache entries as misses."""
    try:
        path = _entry(directory, key)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 512:
                return None
            raw = os.read(fd, 513)
        finally:
            os.close(fd)
        # Compare with the exact bytes we publish. Even duplicate JSON keys,
        # booleans and floating-point representations must be cache misses.
        for width in allowed_widths:
            if _positive_int(width) and raw == _payload(key, width):
                return width
    except (OSError, ValueError, TypeError):
        pass
    return None
