"""Check the optional Ampere backend without downloading or starting a model."""
import json
import os
import shutil
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/gagarin"


def profile(suffix):
    return json.loads((DOCS / f"qwen4-ud-iq4-xs-512k{suffix}.json").read_bytes())


class AmpereProfile(unittest.TestCase):
    def test_only_backend_and_placement_change(self):
        default, fast = profile(""), profile("-ampere")
        self.assertNotEqual(fast["exe"], default["exe"])
        self.assertNotEqual(fast["log"], default["log"])
        self.assertEqual(fast["exe"], "build/qwen4-ampere/strata")
        self.assertFalse(fast["answer_room"])
        self.assertEqual(fast["effort"], "high")
        self.assertEqual(fast["env"]["GAGARIN_Q4_SHORT_PREFILL"], "1")
        self.assertEqual(fast["env"]["STRATA_KV_PREFETCH"], "1")
        self.assertNotIn("STRATA_KV_PREFETCH", default["env"])
        self.assertEqual(fast["env"]["STRATA_RTX30_Q4_EXACT"], "1")
        args = fast["args"].copy()
        i = args.index("--kv-resident")
        self.assertEqual(args[i + 1], "131072")
        del args[i:i + 2]
        self.assertEqual(args[args.index("--max-context") + 1], "524288")
        width = args.index("--prefill") + 1
        self.assertEqual(args[width], "4096")
        args[width] = default["args"][width]
        self.assertEqual(args, default["args"])
        for key in ("host", "port", "tokenizer", "model_name"):
            self.assertEqual(fast[key], default[key])

    def test_build_script(self):
        # Windows can resolve bare "bash" to the WSL launcher without a distribution.
        bash = "bash"
        git = shutil.which("git")
        if os.name == "nt" and git:
            git_root = Path(git).resolve().parents[1]
            for folder in (git_root / "bin", git_root / "usr/bin"):
                if (folder / "bash.exe").is_file():
                    bash = str(folder / "bash.exe")
                    break
        subprocess.run([bash, "-n", "tools/qwen4/build-ampere.sh"], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
