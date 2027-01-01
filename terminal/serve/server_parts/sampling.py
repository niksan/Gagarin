"""Encode OpenAI request settings into ordered GEN arguments for each engine."""
from __future__ import annotations

import math

from serve import hy4_kind, inkling_kind, ling32_kind, logit_bias
from serve.server_parts.base import HOLD_KEY, KEEP_CKPT_KEY
from serve.server_parts.core import allowed_ids, top_logprobs


# API field, engine key, neutral value or inclusive upper bound.
PENALTY_FIELDS = (
    ("repetition_penalty", "penalty_repeat", 1.0),
    ("frequency_penalty", "penalty_freq", 0.0),
    ("presence_penalty", "penalty_present", 0.0),
)
TUNING_FIELDS = (
    ("pcie_frac", "pcie_frac", 1),
    ("spec_min_p", "spec_min_p", 1),
    ("prefill_pipe", "pipe", 262144),
)


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _sampler(req, *, strict, minimal):
    # Q4S rejects booleans. Other protocols historically accept them as
    # numbers for temperature, penalties and seed. Preserve that wire format.
    def numeric(v):
        return isinstance(v, (int, float)) and not (strict and isinstance(v, bool))

    keys = ""
    t, tp, tk = req.get("temperature"), req.get("top_p"), req.get("top_k")
    if numeric(t) and float(t) > 0:
        keys += f" temperature={float(t)!r}"
    if numeric(tp) and float(tp) < 1:
        keys += f" top_p={float(tp)!r}"
    if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
    if not minimal:
        mp = req.get("min_p")
        if numeric(mp) and 0 < float(mp) <= 1:
            keys += f" min_p={float(mp)!r}"
        active = False
        for field, key, neutral in PENALTY_FIELDS:
            value = req.get(field)
            if numeric(value) and float(value) != neutral:
                keys += f" {key}={float(value)!r}"
                active = True
        if active:
            window = req.get("penalty_last_n")
            keys += f" penalty_last_n={window if _positive_int(window) else 64}"
    seed = req.get("seed")
    if isinstance(seed, int) and seed > 0 and not (strict and isinstance(seed, bool)):
        keys += f" seed={seed}"
    return keys


def _loop(req):
    keys = ""
    passes, omega = req.get("loop_passes"), req.get("loop_cd_omega")
    if _positive_int(passes):
        keys += f" loop_passes={passes}"
    if isinstance(omega, (int, float)) and not isinstance(omega, bool) and math.isfinite(float(omega)):
        keys += f" loop_cd_omega={float(omega)!r}"
    thinking = req.get("loop_cd_thinking")
    if isinstance(thinking, bool):
        keys += f" loop_cd_thinking={int(thinking)}"
    return keys


def _tuning(req):
    tune = req.get("strata_tune")
    if not isinstance(tune, dict):
        return ""
    keys = ""
    for field, key, upper in TUNING_FIELDS:
        v = tune.get(field)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= float(v) <= upper:
            keys += f" {key}={float(v)!r}"
    aux = tune.get("aux_cpus")
    if isinstance(aux, (int, float)) and aux in (0, 1):
        keys += f" aux_cpus={int(aux)}"
    return keys


def _pin(req):
    prefix = req.get("strata_prefix")
    n = prefix.get("tokens") if isinstance(prefix, dict) else None
    return f" pin={n}" if _positive_int(n) else ""


def _images(paths, encoder):
    return "".join(" image=" + encoder(p) for p in paths or ())


def projection_key(sampling: dict) -> str:
    """An omitted key retains the engine's projection default."""
    on = sampling.get("experimental_speed_projection")
    return f" cvec={int(on)}" if isinstance(on, bool) else ""


def sampling_keys(sampling: dict, *, hy4=False, inkling=False, ling32=False, split=False, q4s=False) -> str:
    """Only send keys supported by this protocol. Some engines reject unknown keys."""
    keys = _sampler(sampling, strict=q4s, minimal=ling32 and not q4s)
    images = sampling.get("strata_hy4_images")
    if q4s or ling32:
        return keys + (_loop(sampling) if q4s else "") + _images(images, ling32_kind.encode_path)
    raw = sampling.get("_hy4_flash_raw")
    if raw is not None:
        reuse, ignore = raw
        keys = f" temperature=0 cache_prompt={int(reuse)} ignore_eos={int(ignore)}" + keys
    if hy4 or inkling:
        keys += _images(images, hy4_kind.encode_path)
        keys += _images(sampling.get("strata_inkling_images"), inkling_kind.encode_path)
        if inkling:
            keys += _pin(sampling)
            if sampling.get(KEEP_CKPT_KEY) is True:
                keys += " ckpt=0"
        return keys

    keys += _tuning(sampling)
    hold = sampling.get(HOLD_KEY)
    if (isinstance(hold, tuple) and len(hold) == 2 and _positive_int(hold[0])
            and isinstance(hold[1], int) and not isinstance(hold[1], bool) and hold[1] >= 0):
        keys += f" hold={hold[0]}:{hold[1]}"
    if sampling.get("strata_checkpoint") is False:
        keys += " ckpt=0"
    if not split:
        keys += _loop(sampling)
    keys += _images(images, hy4_kind.encode_path)
    ik = sampling.get("strata_img_keys")
    if isinstance(ik, list) and ik and all(isinstance(k, str) and k and
                                          all(c in "0123456789abcdef" for c in k) for k in ik):
        keys += " img_keys=" + ",".join(ik)
    keys += _pin(sampling)
    k = top_logprobs(sampling)
    if k is not None:
        keys += f" logprobs={k}"
        ids = allowed_ids(sampling)
        if ids:
            keys += " allowed=" + ",".join(str(i) for i in ids)
    return keys + projection_key(sampling) + logit_bias.engine_key(sampling.get("logit_bias"))
