"""A preview can reuse discovery work, but the next preview must see disk changes."""
from unittest import TestCase, mock

from strata_cli.launch.runner import Runner
from strata_cli.launch.settings import LaunchSettings
from tests.terminal.launch_support import Home, HW_24, catalog


class PlanReads(TestCase):
    def test_one_model_list_per_preview_and_no_stale_rows(self):
        with Home():
            cat = catalog(HW_24)
            run = Runner(LaunchSettings(family="qwen4-35b-a3b", model="UD-IQ4_XS",
                                        vision="off", context=32768), catalog=cat)
            with mock.patch.object(cat.strata, "model_table", wraps=cat.strata.model_table) as build:
                first = run.plan()
                self.assertEqual(build.call_count, 1)
                self.assertEqual(run.plan(), first)
                self.assertEqual(build.call_count, 2)

    def test_failed_plan_does_not_leak_a_snapshot(self):
        with Home():
            cat = catalog(HW_24)
            run = Runner(LaunchSettings(family="qwen", model="IQ3_XXS"), catalog=cat)
            saved = []
            def fail():
                saved.append(cat.tables())
                self.assertIs(saved[0], cat.tables())
                raise RuntimeError("cancelled")
            with mock.patch.object(run, "check_own_files", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    run.plan()
            self.assertIsNot(saved[0], cat.tables())
