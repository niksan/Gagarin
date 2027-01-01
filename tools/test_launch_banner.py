"""Check terminal output without opening a socket or loading a model."""
import io
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

LAUNCHER = Path(__file__).resolve().parents[1] / "gagarin"


class Terminal(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


class LaunchBannerTests(unittest.TestCase):
    def launch(self, *args, tty=True, cols=80, **env):
        out = Terminal() if tty else io.StringIO()
        settings = {"TERM": "xterm-256color", "COLORTERM": "truecolor", "COLUMNS": str(cols)}
        with tempfile.TemporaryDirectory() as home, \
             patch.dict(os.environ, {"HOME": home, "USERPROFILE": home, **settings, **env}, clear=True), \
             patch.object(sys, "stdout", out), patch.object(sys, "argv", [str(LAUNCHER), *args]), \
             patch.object(Path, "is_file", return_value=True), patch.object(os, "execv") as execute:
            runpy.run_path(str(LAUNCHER), run_name="__main__")
        return out.getvalue(), execute

    def test_interactive_launch_does_not_change_engine_arguments(self):
        for model in ("muse", "qwen4", "nemo"):
            with self.subTest(model=model):
                output, execute = self.launch(model, "--port", "8082")
                self.assertIn("▀", output)
                self.assertIn("38;2;198;244;50", output)
                self.assertIn(model, output)
                self.assertIn("http://127.0.0.1:8082/v1", output)
                execute.assert_called_once()
                self.assertEqual(execute.call_args.args[1][-4:], ["--host", "127.0.0.1", "--port", "8082"])

    def test_redirected_and_small_terminals_keep_the_status_line(self):
        for options in ({"tty": False}, {"cols": 40}, {"TERM": "dumb"}):
            output, _ = self.launch("muse", **options)
            self.assertEqual(output, "Gagarin · muse · http://127.0.0.1:8080/v1\n")

    def test_preview_is_safe_and_can_be_monochrome(self):
        output, execute = self.launch("qwen4", "--banner", NO_COLOR="1")
        self.assertIn("▀", output)
        self.assertNotIn("\033", output)
        execute.assert_not_called()

    def test_localized_slogan_and_port(self):
        output, _ = self.launch("muse", "--port", "9011", "--banner", LANG="ru_RU.UTF-8")
        self.assertIn("Поехали!", output)
        self.assertIn(":9011/v1", output)
        output, _ = self.launch("muse", "--banner", LANG="ru_RU.UTF-8", LC_ALL="C.UTF-8")
        self.assertIn("Let's go!", output)

    def test_dry_run_stays_machine_readable(self):
        output, execute = self.launch("nemo", "--dry-run")
        self.assertEqual(len(output.splitlines()), 1)
        self.assertNotIn("\033", output)
        self.assertIn("--config", output)
        execute.assert_not_called()

    def test_rocket_has_square_pixels_and_the_profile_silhouette(self):
        output, _ = self.launch("muse", "--banner")
        lines = re.sub(r"\033\[[0-9;]*m", "", output).strip("\n").splitlines()
        self.assertEqual(len(lines), 10)
        self.assertTrue(all(len(line) <= 55 for line in lines))
        self.assertIn("▄", output)


if __name__ == "__main__":
    unittest.main()
