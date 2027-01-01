"""Exercise both build entry points with local Git and a recording CMake stub."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .backends import build as driver
else:
    from backends import build as driver

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {"nemo": "tools/nemo/build.sh", "qwen4-ampere": "tools/qwen4/build-ampere.sh"}
LOCK = Path("tools/backends/strata.lock.json")


class BuildLockTests(unittest.TestCase):
    def test_legacy_entry_points_forward_options(self):
        for backend, name in SCRIPTS.items():
            body = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn(f'tools/backends/build.py" {backend} "$@"', body)

    def test_pinned_revision_and_reviewed_patch(self):
        lock = json.loads((ROOT / LOCK).read_bytes())
        self.assertRegex(lock["revision"], r"^[0-9a-f]{40}$")
        patch = lock["backends"]["qwen4-ampere"]["patch"]
        self.assertEqual(patch["sha256"], hashlib.sha256((ROOT / patch["file"]).read_bytes()).hexdigest())


class BackendBuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.repo = self.tmp / "local project"
        self.upstream = self.tmp / "upstream"
        self.upstream.mkdir()
        self.env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                        GIT_ALLOW_PROTOCOL="file")
        self.env.pop("JOBS", None)
        (self.repo / "tools/qwen4").mkdir(parents=True)
        (self.repo / LOCK).parent.mkdir()

        self.lock = json.loads((ROOT / LOCK).read_bytes())
        patch = self.lock["backends"]["qwen4-ampere"]["patch"]
        self.patch = self.repo / patch["file"]
        self.target = patch["target"]
        diff = (f"--- a/{self.target}\n+++ b/{self.target}\n"
                "@@ -1,2 +1,2 @@\n-original\n+patched\n context\n")
        self.patch.write_bytes(diff.encode())
        patch["sha256"] = hashlib.sha256(self.patch.read_bytes()).hexdigest()
        self.git(self.upstream, "init", "--quiet")
        self.git(self.upstream, "config", "uploadpack.allowFilter", "true")
        for backend in self.lock["backends"].values():
            for directory in backend["sparse"]:
                folder = self.upstream / directory
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "test.txt").write_text(directory)
        target = self.upstream / self.target
        target.parent.mkdir(parents=True)
        target.write_bytes(b"original\ncontext\n")
        self.git(self.upstream, "add", ".")
        self.git(self.upstream, "-c", "user.name=Test", "-c", "user.email=test@example.com",
                 "commit", "--quiet", "-m", "fixture")
        patch["before"] = self.git(self.upstream, "hash-object", self.target)
        target.write_bytes(b"patched\ncontext\n")
        patch["after"] = self.git(self.upstream, "hash-object", self.target)
        self.lock.update(repository=self.upstream.as_uri(), revision=self.git(self.upstream, "rev-parse", "HEAD"))
        (self.repo / LOCK).write_text(json.dumps(self.lock))

        self.calls = []

    def git(self, repo, *args):
        return subprocess.check_output(["git", "-C", repo, *args], env=self.env, text=True).strip()

    def build(self, backend, *args, error=None):
        # Exercise the real Git operations on every platform without requiring
        # a shell-specific executable stub or a CUDA toolkit for the CMake step.
        def record(*tokens):
            self.calls.append([str(t) for t in tokens])

        argv = [backend, *map(str, args)]
        with patch.object(driver, "ROOT", self.repo), patch.object(driver, "LOCK", self.repo / LOCK), \
                patch.dict(os.environ, self.env, clear=True), patch.object(driver, "cmake", record), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            if error is None:
                driver.main(argv)
            else:
                with self.assertRaises(SystemExit) as caught:
                    driver.main(argv)
                self.assertNotEqual(caught.exception.code, 0)
                self.assertIn(error, err.getvalue())
        return self.repo / "build" / backend / "source"

    def test_isolated_builds_and_offline_rebuild(self):
        nemo = self.build("nemo")
        self.env["JOBS"] = "6"
        qwen = self.build("qwen4-ampere")
        self.assertTrue((nemo / "terminal/serve").is_dir())
        self.assertFalse((nemo / self.target).exists())
        self.assertFalse((qwen / "terminal").exists())
        self.assertEqual((qwen / self.target).read_text(), "patched\ncontext\n")
        expected = [
            ["-S", str(nemo / "engine/src/nemochonk"), "-B", str(nemo.parent), "-G", "Ninja",
             "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=86-real"],
            ["--build", str(nemo.parent), "--target", "ncx", "-j", "2"],
            ["-S", str(qwen / "engine"), "-B", str(qwen.parent), "-G", "Ninja",
             "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=86-real",
             "-DSTRATA_GEOMETRY=q4_lite", "-DSTRATA_WINDOW_MAX_T=64"],
            ["--build", str(qwen.parent), "--target", "strata", "-j", "6"],
        ]
        self.env["GIT_ALLOW_PROTOCOL"] = ""
        for backend in SCRIPTS:
            self.build(backend, "--check")
        self.assertEqual(self.calls, expected)
        self.env.pop("JOBS")
        self.build("nemo")
        self.env["JOBS"] = "6"
        self.build("qwen4-ampere")
        self.assertEqual(self.calls, expected * 2)

    def test_check_is_read_only(self):
        self.build("nemo", "--check", error="Expected a local Git checkout")
        self.assertFalse((self.repo / "build").exists())
        src = self.build("qwen4-ampere", "--prepare-only")
        self.git(src, "restore", self.target)
        self.build("qwen4-ampere", "--check", error="Expected only")
        self.assertEqual((src / self.target).read_text(), "original\ncontext\n")
        self.build("qwen4-ampere", "--prepare-only")
        self.build("qwen4-ampere", "--check")
        self.assertFalse(self.calls)

    def test_empty_source_is_initialized_without_reusing_callers_repo(self):
        src = self.repo / "build/nemo/source"
        src.mkdir(parents=True)
        self.env.update(GIT_DIR=str(self.upstream / ".git"), GIT_WORK_TREE=str(self.upstream))
        self.build("nemo", "--prepare-only")
        self.assertTrue((src / ".git").is_dir())
        self.assertFalse((src / self.target).exists())
        self.assertTrue((self.upstream / self.target).is_file())

    def test_dirty_sources_and_wrong_revision_are_preserved(self):
        for backend in SCRIPTS:
            with self.subTest(backend=backend):
                src = self.build(backend, "--prepare-only")
                extra = src / "local.txt"
                extra.write_text("mine")
                error = "Local changes" if backend == "nemo" else "Expected only"
                self.build(backend, error=error)
                self.git(src, "add", extra)
                self.build(backend, error=error)
                self.assertEqual(extra.read_text(), "mine")
                self.assertEqual(self.git(src, "diff", "--cached", "--name-only"), extra.name)
                (self.repo / LOCK).write_text(json.dumps(dict(self.lock, revision="a" * 40)))
                self.build(backend, error="fresh --build-root")
                self.assertEqual(self.git(src, "rev-parse", "HEAD"), self.lock["revision"])
                (self.repo / LOCK).write_text(json.dumps(self.lock))
        self.assertFalse(self.calls)

    def test_source_hash_detects_edits_outside_patch(self):
        src = self.build("qwen4-ampere", "--prepare-only")
        target = src / self.target
        target.write_text("patched\ncontext\nextra\n")
        self.build("qwen4-ampere", error="Expected only")
        self.assertEqual(target.read_text(), "patched\ncontext\nextra\n")
        self.assertFalse(self.calls)

    def test_failed_install_keeps_build_clean(self):
        build_root = self.tmp / "separate build"
        self.patch.write_text("changed")
        self.build("qwen4-ampere", "--build-root", build_root, error="Patch checksum mismatch")
        self.assertFalse((build_root / "qwen4-ampere/source").exists())
        self.build("nemo", "--build-root", build_root, "--prepare-only")
        self.assertTrue((build_root / "nemo/source/.git").is_dir())
        self.assertFalse((self.repo / "build").exists())
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
