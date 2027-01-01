"""Prepare and build one pinned Strata backend in its own directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path(__file__).with_name("strata.lock.json")


def git(src, *args, network=False):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    # Keep a caller's repository and index out of the isolated checkout.
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(key, None)
    if not network:
        # Verification must never lazy-fetch from a partial clone.
        env["GIT_ALLOW_PROTOCOL"] = ""
    return subprocess.run(["git", "-C", src, *args], env=env, check=True,
                          stdout=subprocess.PIPE, text=True).stdout.rstrip("\n")


def fetch(src, lock, backend):
    src.mkdir()
    git(src, "init", "--quiet")
    git(src, "remote", "add", "origin", lock["repository"])
    git(src, "sparse-checkout", "init", "--cone")
    git(src, "sparse-checkout", "set", *backend["sparse"])
    git(src, "fetch", "--no-tags", "--depth=1", "--filter=blob:none",
        "origin", lock["revision"], network=True)
    git(src, "checkout", "--quiet", "--detach", lock["revision"], network=True)


def verify(src, revision, backend, *, apply_patch):
    if not (src / ".git").exists() or src.is_symlink():
        raise ValueError(f"Expected a local Git checkout in {src}")
    if git(src, "rev-parse", "HEAD") != revision:
        raise ValueError(f"Expected Strata {revision} in {src}. Use a fresh --build-root.")
    for directory in backend["sparse"]:
        if not (src / directory).is_dir():
            raise ValueError(f"Incomplete checkout. Missing {src / directory}")

    status = ("status", "--porcelain=v1", "--untracked-files=normal")
    changes = git(src, *status)
    patch = backend.get("patch")
    if not patch:
        if changes:
            raise ValueError(f"Local changes in {src}. Check them before rebuilding.")
        return

    path, target = ROOT / patch["file"], patch["target"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != patch["sha256"]:
        raise ValueError(f"Patch checksum mismatch for {path}")
    if git(src, "rev-parse", f"HEAD:{target}") != patch["before"]:
        raise ValueError(f"Unexpected upstream blob for {target}")
    if not changes and apply_patch:
        if git(src, "hash-object", target) != patch["before"]:
            raise ValueError(f"Local changes to {src / target}")
        git(src, "apply", path)
        changes = git(src, *status)
    if changes != f" M {target}" or git(src, "hash-object", target) != patch["after"]:
        raise ValueError(f"Expected only the reviewed {path.name} change in {src}")
    git(src, "apply", "--reverse", "--check", path)


def prepare(build, lock, backend, *, check):
    src = build / "source"
    if check or src.is_symlink() or (src.exists() and any(src.iterdir())):
        verify(src, lock["revision"], backend, apply_patch=not check)
    else:
        # Failed downloads and patches must not leave a half-installed source tree.
        build.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as temp:
            staging = Path(temp) / "source"
            fetch(staging, lock, backend)
            verify(staging, lock["revision"], backend, apply_patch=True)
            staging.rename(src)
    return src


def cmake(*args):
    subprocess.run(["cmake", *args], check=True)


def main(argv=None):
    lock = json.loads(LOCK.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=lock["backends"])
    parser.add_argument("--build-root", type=Path, default=ROOT / "build",
                        help="parent of the backend directories (default: build)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify local sources offline without changes")
    mode.add_argument("--prepare-only", action="store_true", help="prepare sources and skip CMake")
    args = parser.parse_args(argv)
    build = args.build_root.expanduser().resolve() / args.backend
    backend = lock["backends"][args.backend]
    try:
        src = prepare(build, lock, backend, check=args.check)
        print(f"Verified Strata {lock['revision']} in {src}", flush=True)
        if not (args.check or args.prepare_only):
            cmake("-S", src / backend["source"], "-B", build, "-G", "Ninja",
                  "-DCMAKE_BUILD_TYPE=Release", *backend["options"])
            cmake("--build", build, "--target", backend["target"], "-j", os.environ.get("JOBS") or "2")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{args.backend}: {exc}\n")


if __name__ == "__main__":
    main()
