"""One explicit prefill experiment, with automatic reuse for the same installation."""
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import sys

from . import calibration
from .config import derive, option


@dataclass(frozen=True)
class Target:
    model: str
    context: int
    widths: tuple[int, int]
    key: str
    directory: Path


def with_width(model, cmd, base, width, root):
    """Apply the challenger on a copy. The control always uses the untouched backend defaults."""
    if model == "muse":
        return [*cmd, "--ubatch", str(width)], None
    data = base.data.copy()
    if model == "nemo":
        data["env"] = {**data.get("env", {}), "NCX_PP_CHUNK": str(width)}
    else:
        flags = list(data["args"])
        flags[flags.index("--prefill") + 1] = str(width)
        data["args"] = flags
    cfg = derive(root, model, base, data)
    new = cmd.copy()
    new[new.index("--config") + 1] = str(cfg.path)
    return new, cfg


def _assets(model, cmd, cfg):
    """Identify local runners, tokenizer, target and draft by stat, never by loading tensors."""
    yield Path(cmd[2])
    if model == "muse":
        for key in ("--runner", "--gguf", "--draft-gguf"):
            yield Path(option(cmd, key))
        folder = Path(option(cmd, "--model-dir")) / "packed-int4"
        yield folder / "tokenizer.json"
        yield from folder.glob("*config.json")
        yield from folder.glob("*.safetensors")
        yield from folder.glob("*.jinja")
        return
    data = cfg.data
    flags = data["args"]
    folder = Path(data["cwd"])
    yield Path(data["exe"])
    tokenizer = Path(data["tokenizer"])
    yield tokenizer / "tokenizer.json"
    for name in ("chat_template.jinja", "merges.txt", "vocab.json", "token_type.json"):
        if (tokenizer / name).is_file():
            yield tokenizer / name
    if model == "nemo":
        yield folder / option(flags, "--model")
        if data.get("nemochonk_dmtp5"):
            yield folder / data["nemochonk_dmtp5"]
        return
    for key in ("--native", "--ple-gguf", "--draft-model", "--expert-profile", "--mtp-draft-vocab"):
        yield folder / option(flags, key)
    pack = folder / option(flags, "--pack")
    yield pack / "index.txt"
    yield pack / "dense.bin"


def target(model, cmd, cfg, device):
    if cfg and cfg.profile in ("default", "custom"):
        raise ValueError("use --ctx to calibrate a managed profile without changing your JSON")
    if device is None:
        raise ValueError("calibration requires a single identifiable NVIDIA GPU")
    data = cfg.data if cfg else {}
    flags = data.get("args", cmd)
    ctx = int(option(flags, "--max-context", "--max-ctx", "--ctx"))
    if ctx < 32768:
        raise ValueError("calibration requires a context of at least 32K")
    if model == "muse":
        if (any(name in os.environ for name in ("GLIMMER_PREFILL", "GLIMMER_PP_LIMIT"))
                or option(flags, "--ubatch") is not None):
            raise ValueError("custom Muse prefill width")
        widths = (512, 256)
    elif model == "nemo":
        if "NCX_PP_CHUNK" in os.environ or "NCX_PP_CHUNK" in data.get("env", {}):
            raise ValueError("custom NCX prefill width")
        widths = (8192, 4096)
    else:
        if flags.count("--prefill") != 1 or option(data.get("user_args", []), "--prefill") is not None:
            raise ValueError("custom Qwen4 prefill width")
        default = int(option(flags, "--prefill"))
        widths = (default, {4096: 8192, 512: 2048}[default])
    # Stable across ports and memory fluctuations within the same KV tier.
    # Include effective engine overrides, but persist only the digest.
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("GLIMMER_", "STRATA_", "NCX_", "GAGARIN_", "CUDA_", "OMP_"))
           and k != "STRATA_OFFLINE"}
    settings = dict(config=data, args=cmd[3:cmd.index("--host")] if not cfg else [],
                    widths=widths, env=env)
    key = calibration.fingerprint(model, device.signature, ctx, _assets(model, cmd, cfg), settings)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Target(model, ctx, widths, key, cache / "gagarin/prefill")


def reuse(model, cmd, cfg, device, root):
    """An unavailable cache or incomplete installation must never block normal startup."""
    try:
        job = target(model, cmd, cfg, device)
    except (OSError, KeyError, TypeError, ValueError):
        return cmd, cfg, None
    width = calibration.load(job.directory, job.key, job.widths)
    if width == job.widths[1]:
        cmd, cfg = with_width(model, cmd, cfg, width, root)
    return cmd, cfg, width


def _interrupt(signum, frame):
    raise SystemExit(128 + signum)


def run(model, cmd, cfg, device, root):
    # The HTTP server is in its own session. Let the probe's finally block
    # reap the complete process group on terminal closure or service stop.
    with ExitStack() as cleanup:
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None:
                cleanup.callback(signal.signal, sig, signal.signal(sig, _interrupt))
        return _experiment(model, cmd, cfg, device, root)


def _experiment(model, cmd, cfg, device, root):
    from . import probe

    try:
        job = target(model, cmd, cfg, device)
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete or unsupported launch profile") from exc
    original, alternative = job.widths
    challenger = with_width(model, cmd, cfg, alternative, root)
    runs = [[], []]
    timings = []
    for i, index in enumerate((0, 1, 1, 0), 1):
        print(f"{model} {i}/4  prefill {job.widths[index]}", file=sys.stderr, flush=True)
        args, config = challenger if index else (cmd, cfg)
        rows = probe.measure(model, args, config, job.context)
        runs[index].append(rows)
        # Show raw rates even when identity checks rule out a comparison.
        n = sum(r["n"] for r in rows)
        out = sum(r["out"] for r in rows)
        timed = out - len(rows) if model == "muse" else out
        block = max((r["block"] for r in rows if r.get("block")), default=None)
        timings.append(dict(width=job.widths[index], largest_block=block, prompt_tokens=n, completion_tokens=out,
                            prefill_tok_s=round(n / sum(r["pp_s"] for r in rows), 2),
                            generation_tok_s=round(timed / sum(r["tg_s"] for r in rows), 2),
                            correct=sum(r["passed"] for r in rows)))
    report = calibration.choose(*runs)
    if report["valid"]:
        blocks = [t["largest_block"] or 0 for t in timings]
        if (not all(0 < t["largest_block"] <= t["width"] for t in timings if t["largest_block"] is not None)
                or not all(blocks) or (blocks[0], blocks[1]) != (blocks[3], blocks[2])
                or max(blocks) <= min(job.widths)):
            report.update(valid=False, accepted=False, reason="distinct prefill blocks not verified")
    if target(model, cmd, cfg, device) != job:
        raise ValueError("installation changed during calibration")
    selected = alternative if report["accepted"] else original
    saved = calibration.store(job.directory, job.key, selected, report)
    return dict(model=model, context=job.context, control=original, candidate=alternative,
                cached_width=selected if saved else None, runs=timings, **report)
