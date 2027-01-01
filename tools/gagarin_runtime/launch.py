"""Translate a Gagarin request into one of the three existing server CLIs."""
import argparse
import json
import os
from pathlib import Path
import shlex

from . import autotune, hardware
from .banner import launch_banner
from .config import Config, option, read_config
from .profiles import CATALOG, MODELS, ROOT, parse_context, resolve_config


def muse_args(args):
    spec = CATALOG["muse"]
    data = Path(os.environ.get("GAGARIN_DATA", Path.home() / ".local/share/gagarin"))
    folder = data / "muse"
    if "GAGARIN_DATA" not in os.environ and not folder.exists() and (ROOT / "models/muse").is_dir():
        folder = ROOT / "models/muse"
    folder = args.model_dir or folder
    sample = spec["sampling"]
    return [
        ROOT / "engine/src/glimmer15/glimmer_serve.py", "serve",
        "--runner", ROOT / "build/muse/glimmer_runner", "--model-dir", folder,
        "--gpus", "1", "--max-ctx", args.ctx or spec["context"], "--max-tokens", "0",
        "--reasoning-effort", "high", "--temperature", sample["temperature"],
        "--top-k", sample["top_k"], "--top-p", sample["top_p"],
        "--gguf", folder / spec["target"], "--draft-gguf", folder / spec["draft"], *spec["args"]
    ]


def backend_config(args, device=None):
    if args.ctx or args.profile:
        return resolve_config(args.model, ROOT, context=args.ctx, profile=args.profile, device=device)
    # Legacy invocations accept arbitrary user configs, including paths not
    # prepared yet when printing --dry-run. Let the server parse them.
    settings = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    default = ROOT / "build/nemo/runner.json" if args.model == "nemo" else settings / "gagarin/qwen4.json"
    if not args.config and not default.is_file():
        if args.model == "qwen4":
            return resolve_config("qwen4", ROOT, device=device)
        alternate = ROOT / "build/nemo/runner-512k-grow.json"
        if alternate.is_file():
            return resolve_config("nemo", ROOT, profile="elastic")
    path = args.config or default
    return Config(path, "custom" if args.config else "default", read_config(path) if args.show_profile else {})


def command(args, extra, device=None):
    cfg = None
    if args.model == "muse":
        backend = muse_args(args)
    else:
        cfg = backend_config(args, device)
        base = ROOT / "build/nemo/source" if args.model == "nemo" else ROOT
        backend = [base / "terminal/serve/server.py", "--engine", "strata", "--config", cfg.path]
    cmd = [ROOT / ".venv/bin/python", "-Bu", *backend, "--host", "127.0.0.1", "--port", args.port, *extra]
    return list(map(str, cmd)), cfg


def describe(args, cmd, cfg, device=None, calibrated=None):
    # Whitelist the preview fields. Custom JSON and server options can contain credentials.
    data = cfg.data if cfg else {}
    flags = [*data.get("args", []), *data.get("user_args", [])] if cfg else cmd
    ctx = option(flags, "--ctx", "--max-ctx", "--capacity", "--max-context")
    width = option(flags, "--prefill", "--ubatch")
    if args.model == "muse" and not width:
        width = "512" if "--adaptive-prefill" in flags else None
    if args.model == "nemo":
        width = str((data.get("env") or {}).get("NCX_PP_CHUNK", os.environ.get("NCX_PP_CHUNK", "8192")))
    resident = option(flags, "--kv-resident") or data.get("kv_resident")
    sampling = data.get("sampling") or {}
    temperature = sampling.get("temperature") if cfg else float(option(flags, "--temperature"))
    effort = data.get("reasoning_effort", data.get("effort")) if cfg else option(flags, "--reasoning-effort")
    return dict(model=args.model, model_name=data.get("model_name", MODELS[args.model]),
                profile=cfg.profile if cfg else "iq3-s", config=str(cfg.path) if cfg else None,
                engine=data.get("exe") if cfg else option(flags, "--runner"),
                context=int(ctx) if ctx else None, port=args.port, temperature=temperature, reasoning_effort=effort,
                kv=option(flags, "--kv" if cfg else "--kv-type"),
                kv_grow=data.get("kv_grow"), kv_resident=int(resident) if resident is not None else None,
                hardware=device.summary() if device else None, calibrated_width=calibrated,
                prefill=int(width) if width and width.isdecimal() else width)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gagarin", description="Start a local Gagarin model server.")
    parser.add_argument("model", choices=tuple(MODELS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true",
                      help="compare two prefill settings locally and cache a verified choice")
    mode.add_argument("--banner", action="store_true", help="preview the terminal banner and exit")
    mode.add_argument("--dry-run", action="store_true", help="show the command without loading weights")
    mode.add_argument("--show-profile", action="store_true", help="print resolved settings as JSON without starting a server")
    parser.add_argument("--model-dir", type=Path, help="directory with the Muse GGUFs and packed-int4/")
    parser.add_argument("--config", type=Path, help="local Qwen4 or NemoChonk JSON profile")
    parser.add_argument("--ctx", type=parse_context, help="context size in tokens, e.g. 256k or 524288")
    parser.add_argument("--profile", help="Qwen4: ampere, builtin, iq3-s. NemoChonk: elastic, auto")
    parser.add_argument("--port", type=int, default=8080)
    args, extra = parser.parse_known_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port outside 1..65535")
    if args.model == "muse" and (args.config or args.profile):
        parser.error("--config and --profile apply to qwen4 and nemo")
    if args.config and (args.ctx or args.profile):
        parser.error("choose either --config or managed --ctx/--profile settings")
    if args.model_dir and args.model != "muse":
        parser.error("--model-dir applies to muse")
    if args.ctx and any(x.split("=")[0] in ("--max-ctx", "--capacity", "--max-context") for x in extra):
        parser.error("use only one context option")
    if args.banner:
        print(launch_banner(args.model, args.port))
        return
    managed = not args.config and not args.profile
    automatic = managed and not extra
    if args.calibrate and not automatic:
        parser.error("--calibrate requires a managed launch without backend options")
    if args.model in ("muse", "nemo"):
        os.environ.setdefault("OMP_NUM_THREADS", "8" if args.model == "muse" else "4")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.model == "muse":
        os.environ.setdefault("GLIMMER_CHUNK", "1024")
    try:
        ordinal = option(extra, "--gpu") if args.model != "muse" else None
        device = hardware.detect(ordinal) if managed or args.show_profile else None
        cmd, cfg = command(args, extra, device)
        if cfg and hardware.overrides_device(cfg.data):
            # The server supplies its own device mask. Parent telemetry no longer applies.
            if managed and device:
                cmd, cfg = command(args, extra)
            device = None
        calibrated = None
        if args.calibrate:
            if not Path(cmd[0]).is_file():
                parser.error("create .venv in the Gagarin checkout first")
            report = autotune.run(args.model, cmd, cfg, device, ROOT)
            print(json.dumps(report, indent=2))
            if report["cached_width"] is None:
                raise SystemExit(1)
            return
        if automatic and device:
            cmd, cfg, calibrated = autotune.reuse(args.model, cmd, cfg, device, ROOT)
        if args.show_profile:
            print(json.dumps(describe(args, cmd, cfg, device, calibrated), indent=2))
            return
        if args.dry_run:
            print(shlex.join(cmd))
            return
        if not Path(cmd[0]).is_file():
            parser.error("create .venv in the Gagarin checkout first")
        if cfg:
            cfg.materialize()
        if args.model == "nemo" and (not Path(cmd[2]).is_file() or not cfg.path.is_file()):
            parser.error("run bash tools/nemo/build.sh and python tools/nemo/prepare.py first")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(launch_banner(args.model, args.port), flush=True)
    os.execv(cmd[0], cmd)
