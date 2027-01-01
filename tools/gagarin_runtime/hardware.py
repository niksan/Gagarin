"""Read-only, single-GPU discovery and launch policies."""
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
import subprocess

_UUID = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.IGNORECASE)


@dataclass(frozen=True)
class Device:
    name: str
    capability: str
    total_mib: int
    free_mib: int
    driver: str

    @property
    def sm86(self) -> bool:
        return self.capability == "8.6"

    @property
    def signature(self) -> str:
        fields = (self.name, self.capability, self.total_mib, self.driver)
        return hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:16]

    def summary(self) -> dict:
        return asdict(self)


def _visible(rows, ordinal=None):
    """Resolve a single CUDA device. CUDA's fastest-first order is opaque to nvidia-smi."""
    # The HTTP servers translate --gpu to a PCI-ordered CUDA mask.
    if ordinal is not None:
        if not ordinal.isascii() or not ordinal.isdecimal():
            return None
        index = int(ordinal)
        return sorted(rows)[index] if index < len(rows) else None
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return rows[0] if len(rows) == 1 else None
    mask = mask.strip()
    if mask.startswith("GPU-") and len(mask) > 4:
        matches = [row for row in rows if row[1].startswith(mask)]
        return matches[0] if len(matches) == 1 else None
    if not mask.isascii() or not mask.isdecimal():
        return None
    if len(rows) > 1 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        return None
    ordinal = int(mask)
    return sorted(rows)[ordinal] if ordinal < len(rows) else None


def detect(ordinal=None) -> Device | None:
    """Probe once. Keep the PCI address and UUID local to device selection."""
    fields = "pci.bus_id,uuid,name,compute_cap,memory.total,memory.free,driver_version,mig.mode.current"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, encoding="utf-8", timeout=2)
        rows = []
        for row in csv.reader(output.splitlines(), skipinitialspace=True, strict=True):
            bus, uuid, name, sm, total, free, driver, mig = (value.strip() for value in row)
            if (not re.fullmatch(r"[0-9a-f]{8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus.lower())
                    or not _UUID.fullmatch(uuid)
                    or mig not in ("[N/A]", "N/A", "Disabled")):
                return None
            rows.append((bus.lower(), uuid, name, sm, total, free, driver))
        if len({row[0] for row in rows}) != len(rows):
            return None
        selected = _visible(rows, ordinal)
        if selected is None:
            return None
        _, _, name, sm, total, free, driver = selected
        if (not name or name in ("N/A", "[N/A]") or not name.isprintable() or _UUID.search(name)
                or not re.fullmatch(r"[0-9]+\.[0-9]+", sm)
                or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver)
                or not total.isdecimal() or not free.isdecimal()):
            return None
        total, free = int(total), int(free)
        if free > total or not total:
            return None
        return Device(name, sm, total, free, driver)
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError):
        return None


def overrides_device(data):
    env = data.get("env") or {}
    return (any(key in data for key in ("gpu", "gpu_roles"))
            or any(key in env for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"))
            or data.get("backend") in ("sycl", "hip", "cpu"))


def prefer_ampere(device: Device | None) -> bool:
    """Without telemetry keep the launcher's existing installed-build preference."""
    return device is None or (device.sm86 and device.total_mib >= 24000)


def elastic_kv(device: Device | None) -> bool:
    """Use NCX on-demand KV at 512K on the same GPU class as Qwen4 Ampere."""
    return prefer_ampere(device)


def kv_resident(device: Device | None, ctx: int) -> int:
    """Estimate Qwen4 INT8 KV residency. The full window remains backed by host RAM."""
    # At 23,000 MiB free, 128K positions left room for all 10,240 experts on the 3090.
    # Each position takes 1,056 bytes in each of ten QSA layers. Stay within the
    # tested tiers even when the 32K floor cannot cover the full deficit.
    if device is None or not prefer_ampere(device):
        return min(ctx, 131072)
    deficit = (23000 - device.free_mib) * 1024**2
    for positions in (131072, 65536):
        if (131072 - positions) * 1056 * 10 >= deficit:
            return min(ctx, positions)
    return min(ctx, 32768)
