"""Common checks and units for the local Gagarin HTTP benchmarks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading

if __package__ == "tools.bench":
    from ..gagarin_runtime.profiles import MODELS, SAMPLING, parse_context
else:
    # Direct scripts and tests run from tools/ import bench as a top-level module.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gagarin_runtime.profiles import MODELS, SAMPLING, parse_context


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def uncached(result):
    """Require a counter and reject contradictory reports of prefix reuse."""
    usage = result["usage"]
    details = usage.get("prompt_tokens_details") or {}
    timings = result.get("timings") or {}
    counts = [source[key] for source in (details, usage, timings)
              for key in ("cached_tokens", "cache_n", "reused") if source.get(key) is not None]
    return bool(counts) and all(type(n) is int and n == 0 for n in counts)


def measurement(result):
    """Normalize one completed, cold request to the units in the RTX 3090 CSVs."""
    if result["finish"] != "stop":
        raise ValueError(f"incomplete response ({result['finish']})")
    if not uncached(result):
        raise ValueError("expected zero cached tokens in all reported counters")
    usage = result["usage"]
    timing = result["timings"] or {}
    n, out = usage["prompt_tokens"], usage["completion_tokens"]
    if any(type(x) is not int or x <= 0 for x in (n, out)):
        raise ValueError("invalid token counts")
    total = usage.get("total_tokens", n + out)
    if type(total) is not int or total != n + out:
        raise ValueError("total_tokens differs from prompt and completion counts")
    if result["model"] == MODELS["muse"]:
        # The Muse runner starts its generation timer after sampling the first ID.
        timed = out - 1
        pp, tg = timing.get("pp_s"), timing.get("seconds")
        units_per_second = 1
        prompt_n = timing.get("n", n)
    elif result["model"] in (MODELS["qwen4"], MODELS["nemo"]):
        timed = timing.get("predicted_n")
        pp, tg = timing.get("prompt_ms"), timing.get("predicted_ms")
        units_per_second = 1000
        prompt_n = timing.get("prompt_n")
        if timed != out:
            raise ValueError("predicted_n differs from completion_tokens")
    else:
        raise ValueError("unknown timing format for model")
    if type(prompt_n) is not int or prompt_n != n:
        raise ValueError("timed input differs from prompt_tokens")
    if type(timed) is not int or timed <= 0:
        raise ValueError("no timed generation tokens")
    wall = result["wall_s"]
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (pp, tg, wall)):
        raise ValueError("missing or invalid prefill, generation or wall time")
    return dict(n=n, out=out, timed=timed, pp_s=pp / units_per_second, tg_s=tg / units_per_second, wall_s=wall)


@contextmanager
def monitor_gpu(device):
    """Opt-in device-wide samples. Keep initialization outside the HTTP timer."""
    stats = {}
    if device is None:
        yield stats
        return

    def read_mib():
        return int(subprocess.check_output(
            ["nvidia-smi", f"--id={device}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=10, text=True))

    done = threading.Event()
    stats.update(gpu=device, gpu_peak_mib=read_mib(), gpu_samples=1)

    def poll():
        while not done.wait(0.25):
            stats["gpu_peak_mib"] = max(stats["gpu_peak_mib"], read_mib())
            stats["gpu_samples"] += 1

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(poll)
        try:
            yield stats
        finally:
            done.set()
        future.result()  # A failed sample must not silently become a plausible peak.
