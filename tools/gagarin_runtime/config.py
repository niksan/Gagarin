"""Resolve a backend configuration without mutating prepared profiles."""
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class Config:
    path: Path
    profile: str
    data: dict
    generated: bool = False

    def materialize(self):
        if not self.generated:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if read_config(self.path) != self.data:
                raise ValueError(f"generated profile was edited: {self.path}. Use --config to load it explicitly")
            return
        # The server also uses this path for its web settings. Publish a
        # complete, private file in one rename, even for simultaneous starts.
        with tempfile.TemporaryDirectory(dir=self.path.parent) as temp:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=temp, delete=False) as out:
                json.dump(self.data, out, indent=2)
                out.write("\n")
            Path(out.name).replace(self.path)


def read_config(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for field in ("args", "user_args"):
        if field in data and not isinstance(data[field], list):
            raise ValueError(f"{path}: {field} must be a list")
    if data.get("sampling") is not None and not isinstance(data["sampling"], dict):
        raise ValueError(f"{path}: sampling must be a JSON object")
    return data


def option(args, *names):
    """Last value wins, matching the engine command line."""
    result = None
    for i, arg in enumerate(args):
        if not isinstance(arg, str) or not arg.startswith("--"):
            continue
        key, *value = re.split(r"=|\s+", arg, maxsplit=1)
        if key in names:
            if not value and i + 1 == len(args):
                raise ValueError(f"missing value for {key}")
            result = value[0] if value else str(args[i + 1])
    return result


def managed_config(root, model, base, context, *, sampling, elastic=False, resident=None):
    key = "--ctx" if model == "nemo" else "--max-context"
    cfg = dict(base.data)
    args = list(cfg.get("args", []))
    if args.count(key) != 1 or not option(args, key) or option(cfg.get("user_args", []), key) is not None:
        raise ValueError(f"expected a single {key} in {base.path}")
    if model == "qwen4" and Path.cwd().resolve() != root.resolve():
        # The checked-in profile paths are relative to the project root.
        for field in ("cwd", "tokenizer", "log", "exe"):
            cfg[field] = str(root / cfg[field])
    if context is not None:
        args[args.index(key) + 1] = str(context)
    if resident is not None:
        if args.count("--kv-resident") != 1 or option(cfg.get("user_args", []), "--kv-resident"):
            raise ValueError(f"expected a single --kv-resident in {base.path}")
        args[args.index("--kv-resident") + 1] = str(resident)
    cfg.update(args=args, answer_room=False)
    cfg.setdefault("reasoning_effort", cfg.get("effort", "high"))
    cfg.setdefault("sampling", dict(sampling))
    if elastic:
        cfg.update(kv_resident=0, kv_grow=True)
    return derive(root, model, base, cfg)


def derive(root, model, base, cfg):
    """Compute a private path now and write only when the server actually starts."""
    if cfg == base.data:
        return base
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    path = root / "build/profiles" / f"{model}-{base.profile}-{digest}.json"
    return Config(path, base.profile, cfg, generated=True)
