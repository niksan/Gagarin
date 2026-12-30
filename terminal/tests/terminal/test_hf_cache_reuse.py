"""Unit tests for #10926: read-only Hugging Face Hub cache recognition."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import discovery, transfer  # noqa: E402


class ParseHfResolveUrlTests(unittest.TestCase):
    def test_parses_standard_and_mirror_urls(self):
        rev = "a" * 40
        self.assertEqual(
            discovery.parse_hf_resolve_url(f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{rev}/UD-Q4_K_XL/model-00001.gguf"),
            ("unsloth/Qwen4-35B-A3B-GGUF", rev, "UD-Q4_K_XL/model-00001.gguf"),
        )
        self.assertEqual(
            discovery.parse_hf_resolve_url("https://hf.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Balanced.strata"),
            ("strata-engine/Qwen4-35B-A3B-Strata", "main", "Balanced.strata"),
        )
        self.assertEqual(
            discovery.parse_hf_resolve_url(
                "https://mirror.example.org/org/repo/resolve/main/file%20name.gguf",
                environ={"HF_ENDPOINT": "https://mirror.example.org"},
            ),
            ("org/repo", "main", "file name.gguf"),
        )

    def test_public_mirror_allows_local_lookup_without_extending_token_scope(self):
        self.assertEqual(discovery.parse_hf_resolve_url("https://hf-mirror.com/org/m/resolve/main/file"),
                         ("org/m", "main", "file"))
        self.assertFalse(transfer._hf_host("hf-mirror.com", {}))

    def test_rejects_non_hf_and_traversal(self):
        self.assertIsNone(discovery.parse_hf_resolve_url("https://example.com/org/repo/resolve/main/a.gguf"))
        self.assertIsNone(discovery.parse_hf_resolve_url("https://huggingface.co/org/repo/blob/main/a.gguf"))
        self.assertIsNone(discovery.parse_hf_resolve_url("https://huggingface.co/org/repo/resolve/main/../secret"))
        self.assertIsNone(discovery.parse_hf_resolve_url("file:///tmp/model.gguf"))
        for part in ("%2E%2E", "%5C", "%2F", "%00", "C%3A"):
            self.assertIsNone(discovery.parse_hf_resolve_url(f"https://hf.co/org/{part}/resolve/main/model.gguf"))


class FindInHfCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _put(self, root: Path, repo: str, rev: str, rel: str, payload: bytes) -> tuple[Path, int, str]:
        target = root / ("models--" + repo.replace("/", "--")) / "snapshots" / rev / Path(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return target, len(payload), hashlib.sha256(payload).hexdigest()

    def test_only_verified_bytes_across_snapshots_and_no_writes_to_cache(self):
        hub = self.base / "hf_home" / "hub"
        cached, size, sha = self._put(hub, "org/model", "a" * 40, "sub/file.gguf", b"verified")
        url = "https://huggingface.co/org/model/resolve/main/sub/file.gguf"
        dst = self.base / "existing.part"
        dst.write_bytes(b"partial")
        with mock.patch.dict(os.environ, {"HF_HOME": str(hub.parent)}):
            for wrong_size, wrong_sha in ((size + 1, sha), (size, "0" * 64), (size, None)):
                self.assertFalse(transfer.copy_from_hf_cache(url, dst, size=wrong_size, sha256=wrong_sha))
                self.assertEqual(dst.read_bytes(), b"partial")
            self.assertTrue(transfer.copy_from_hf_cache(url, dst, size=size, sha256=sha))
        self.assertEqual(dst.read_bytes(), b"verified")
        self.assertEqual(cached.read_bytes(), b"verified")

    def test_cancel_keeps_partial_download_and_removes_staging_file(self):
        import threading
        hub = self.base / "hub"
        _, size, sha = self._put(hub, "org/model", "a" * 40, "file.gguf", b"verified")
        dst = self.base / "existing.part"
        dst.write_bytes(b"old")
        before = set(self.base.iterdir())
        cancel = threading.Event()
        cancel.set()
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}), self.assertRaises(transfer.Cancelled):
            transfer.copy_from_hf_cache("https://hf.co/org/model/resolve/main/file.gguf", dst,
                                        size=size, sha256=sha, cancel=cancel)
        self.assertEqual(dst.read_bytes(), b"old")
        self.assertEqual(set(self.base.iterdir()), before)

        cancel.clear()
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}), self.assertRaises(transfer.Cancelled):
            transfer.copy_from_hf_cache("https://hf.co/org/model/resolve/main/file.gguf", dst,
                                        size=size, sha256=sha, cancel=cancel, progress=lambda *_: cancel.set())
        self.assertEqual(dst.read_bytes(), b"old")
        self.assertEqual(set(self.base.iterdir()), before)

    def test_missing_home_directory_is_a_cache_miss(self):
        hub = self.base / "hub"
        hub.mkdir()
        roots = discovery.hf_cache_roots({"HF_HOME": "~strata-test-nonexistent-user", "HF_HUB_CACHE": str(hub)})
        self.assertIn(hub, roots)

    def test_blob_symlinks_stay_inside_repo_and_are_read_once(self):
        hub = self.base / "hub"
        blob = hub / "models--org--model" / "blobs" / "abc"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b"cached")
        outside = self.base / "other"
        outside.write_bytes(b"secret")
        for rev, target in (("x", outside), ("y", blob), ("z", blob)):
            path = blob.parent.parent / "snapshots" / rev / "weights"
            path.parent.mkdir(parents=True)
            try:
                path.symlink_to(target)
            except OSError:
                self.skipTest("symlinks unavailable")
        candidates = discovery.hf_cache_candidates("https://hf.co/org/model/resolve/x/weights",
                                                   6, environ={"HF_HUB_CACHE": str(hub)})
        self.assertEqual(list(candidates), [blob])

    def test_transfer_download_reuses_hf_cache_without_network(self):
        hub = self.base / "hub"
        rev = "f" * 40
        payload = b"verified-transfer-payload-bytes" * 16
        cached, size, sha = self._put(hub, "strata-engine/TestRepo", rev, "vision.strata", payload)
        url = f"https://huggingface.co/strata-engine/TestRepo/resolve/{rev}/vision.strata"
        dst = self.base / "out" / "vision.strata.part"
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}, clear=False), \
             mock.patch.object(transfer, "_transfer", side_effect=AssertionError("network must not be touched")):
            out = transfer.download(url, dst, size=size, sha256=sha)
        self.assertEqual(out, dst)
        self.assertEqual(dst.read_bytes(), payload)
        self.assertTrue(cached.is_file())  # HF cache untouched

    def test_setup_download_reuses_hf_cache_offline_and_never_modifies_cache(self):
        import setup as setup_mod
        hub = self.base / "hub"
        rev = "b" * 40
        payload = b"gguf-shard-bytes-from-hf-cache" * 32
        cached, size, sha = self._put(hub, "unsloth/Demo-GGUF", rev, "Demo-Q4.gguf", payload)
        url = f"https://huggingface.co/unsloth/Demo-GGUF/resolve/{rev}/Demo-Q4.gguf"
        dst = self.base / "strata_data" / "models" / "Demo-Q4.gguf"
        before_entries = sorted(p.name for p in cached.parent.iterdir())
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}, clear=False), \
             mock.patch.object(setup_mod.acquisition, "require", side_effect=AssertionError("offline")), \
             mock.patch.object(setup_mod, "say"), mock.patch.object(setup_mod, "ok"):
            setup_mod.download(url, dst, what="Demo-Q4.gguf", expect=(size, sha))
        self.assertEqual(dst.read_bytes(), payload)
        self.assertTrue(setup_mod.done(dst))
        self.assertEqual(sorted(p.name for p in cached.parent.iterdir()), before_entries)


if __name__ == "__main__":
    unittest.main()
