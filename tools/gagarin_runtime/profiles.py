"""Local model metadata. Reading the catalog never probes devices or downloads weights."""
import json
from pathlib import Path

from .config import Config, managed_config, read_config

ROOT = Path(__file__).resolve().parents[2]
CATALOG = {
    key: json.loads((ROOT / "profiles" / key / "profile.json").read_bytes())
    for key in ("qwen4", "muse", "nemo")
}
MODELS = {key: item["model"] for key, item in CATALOG.items()}
SAMPLING = {key: item["sampling"] for key, item in CATALOG.items()}
NEMO = CATALOG["nemo"]
CONTEXTS = (32768, 262144, 524288)


def server_sampling(model):
    """The HTTP request accepts top_k=0, but the server JSON requires 1..64."""
    defaults = SAMPLING[model].copy()
    if defaults.get("top_k") == 0:
        del defaults["top_k"]
    return defaults


def parse_context(text):
    """Either an integer token count or a binary K suffix."""
    value = text.lower()
    digits = value.removesuffix("k")
    if not digits.isascii() or not digits.isdecimal() or int(digits) < 1:
        raise ValueError("use a positive token count or a K suffix")
    return int(digits) * (1024 if value.endswith("k") else 1)


def nemo_filename(context, elastic):
    return f"runner-{context // 1024}k-grow.json" if elastic else "runner.json"


def _qwen_profile(root, context):
    weights = root / "models/qwen4"
    ud = (weights / "UD-IQ4_XS/trunk40.gguf").is_file()
    iq = (weights / "trunk40.gguf").is_file()
    if (iq and not ud) or (context == 32768 and (iq or not ud)):
        return "iq3-s"
    if context != 32768 and (root / "build/qwen4-ampere/strata").is_file():
        return "ampere"
    return "builtin"


def _nemo_profile(root, context, profile):
    if profile not in (None, "elastic", "auto"):
        raise ValueError("choose a NemoChonk profile from auto, elastic")
    prepared = root / "build/nemo"
    if profile == "elastic" and context is None:
        context = 524288
    alternate = prepared / nemo_filename(context, True) if context else None
    if profile is None:
        profile = "elastic" if context == 524288 or (alternate and alternate.is_file()) else "auto"
    path = prepared / "runner.json"
    if profile == "elastic" and alternate and alternate.is_file():
        path = alternate
    if not path.is_file():
        raise ValueError("prepare the model first with python tools/nemo/prepare.py")
    return profile, path, context


def resolve_config(model, root, *, context=None, profile=None):
    """Resolve named presets. Plain commands with installed user JSONs bypass this path."""
    if context is not None and context not in CONTEXTS:
        raise ValueError(f"{model} supports --ctx 32k, 256k or 512k")
    if model == "qwen4":
        files = CATALOG[model]["profiles"]
        profile = profile or _qwen_profile(root, context)
        if profile not in files:
            raise ValueError("choose a Qwen4 profile from " + ", ".join(files))
        if profile == "ampere" and context == 32768:
            raise ValueError("ampere reserves 128K KV positions. Use builtin or iq3-s for 32K")
        path = root / files[profile]
    elif model == "nemo":
        profile, path, context = _nemo_profile(root, context, profile)
    else:
        raise ValueError(f"{model} has no managed JSON profile")
    return managed_config(root, model, Config(path, profile, read_config(path)), context,
                          sampling=server_sampling(model), elastic=profile == "elastic")
