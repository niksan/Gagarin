"""Verify the text model and create Gagarin's local NCX profile."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

if __package__ == "tools.nemo":
    from ..gagarin_runtime.profiles import CONTEXTS, NEMO, ROOT, nemo_filename, parse_context, server_sampling
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gagarin_runtime.profiles import CONTEXTS, NEMO, ROOT, nemo_filename, parse_context, server_sampling

BUILD = ROOT / "build/nemo"
TERMINAL = BUILD / "source/terminal"
MODEL = NEMO["target"]
DRAFT = NEMO["draft"]


def verify(folder, manifest):
    for name, size, expected in manifest:
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete file: {path} (expected {size} bytes)")
        print("Checking", name, flush=True)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")


def profile(folder, ram_gib=10, ctx=32768, *, kv_grow=False):
    cfg = {
        "answer_room": False,
        "model_name": NEMO["model"],
        "arch": "nemochonk", "family": "nemochonk",
        "exe": str(BUILD / "ncx"), "cwd": str(TERMINAL),
        "tokenizer": str(BUILD / "tokenizer"), "log": str(BUILD / "server.log"),
        "host": "127.0.0.1", "port": 8080,
        "args": ["--model", str(folder / MODEL), "--ctx", str(ctx), "--kv", "bf16",
                 "--conversation-cache-mib", "0"],
        "nemochonk_dmtp5": str(folder / DRAFT),
        "reasoning_effort": "high",
        "sampling": server_sampling("nemo"),
        "user_args": ["--ram-gib", str(ram_gib), "--vram-reserve-mib", "768"],
    }
    if kv_grow:
        # A zero resident count disables the server's automatic 512K spill.
        # NCX then maps GPU pages as needed and releases idle expert slots.
        cfg.update(kv_resident=0, kv_grow=True)
    return cfg


def profile_path(ctx, kv_grow):
    return BUILD / nemo_filename(ctx, kv_grow)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/nemo")
    parser.add_argument("--ctx", type=parse_context, choices=CONTEXTS, default=32768,
                        help="context window in tokens or K units (default 32k)")
    parser.add_argument("--kv-grow", action="store_true",
                        help="write a separate profile with on-demand KV allocation in VRAM")
    parser.add_argument("--ram-gib", type=int, choices=(10, 14), default=10,
                        help="system RAM budget for the expert cache on a 24 GiB GPU")
    args = parser.parse_args()
    folder = args.model_dir.expanduser().resolve()
    if not (BUILD / "ncx").is_file() or not (TERMINAL / "serve/server.py").is_file():
        parser.error("Build NCX first with bash tools/nemo/build.sh")
    try:
        verify(folder, json.loads(Path(__file__).with_name("files.json").read_text()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    # The server reads a different tokenizer layout. Leave the downloads intact.
    dest = BUILD / "tokenizer"
    if dest.resolve() == (folder / "tokenizer").resolve():
        parser.error("Use separate directories for downloaded and generated tokenizers")
    with tempfile.TemporaryDirectory(dir=BUILD) as staging:
        subprocess.run([sys.executable, "-B", TERMINAL / "tools/nemochonk_tokenizer.py",
                        "--dir", folder / "tokenizer", "--out", staging], check=True,
                       env={**os.environ, "PYTHONPATH": str(TERMINAL)})
        dest.mkdir(exist_ok=True)
        for file in Path(staging).iterdir():
            file.replace(dest / file.name)
    dst = profile_path(args.ctx, args.kv_grow)
    with tempfile.NamedTemporaryFile(mode="w", dir=BUILD, delete=False) as out:
        json.dump(profile(folder, args.ram_gib, args.ctx, kv_grow=args.kv_grow), out, indent=2)
        out.write("\n")
    os.replace(out.name, dst)
    suffix = f" --config {dst.relative_to(ROOT).as_posix()}" if args.kv_grow else ""
    print(f"Ready. Start with ./gagarin nemo{suffix}")


if __name__ == "__main__":
    main()
