"""Accounting at the boundary between native legs, HTTP requests and a scrape."""
import unittest

from serve.server_parts import core


class RequestAccounting(unittest.TestCase):
    def test_multiple_legs_keep_each_draft_source_once(self):
        first = dict(prompt_ms=7, decode_ms=5, reused=8, generated=4,
                     drafts_offered=5, drafts_accepted=3,
                     drafts_by_kind={"dflash2": dict(offered=5, accepted=3)})
        second = dict(prompt_ms=2, decode_ms=4, generated=3,
                      drafts_offered=3, drafts_accepted=2,
                      drafts_by_kind={"lookup": dict(offered=2, accepted=1),
                                      "dflash2": dict(offered=1, accepted=1)})
        result = core.request_stats([first, second])
        self.assertEqual(result["drafts_by_kind"], {
            "dflash2": {"offered": 6, "accepted": 4},
            "lookup": {"offered": 2, "accepted": 1},
        })
        self.assertEqual(result["drafts_offered"], 8)
        self.assertEqual(result["drafts_accepted"], 5)
        self.assertEqual(result["reused"], 8)
        self.assertEqual(first["drafts_by_kind"]["dflash2"]["offered"], 5)
        self.assertEqual(second["drafts_by_kind"]["dflash2"]["offered"], 1)

    def test_an_unreported_final_leg_does_not_erase_earlier_counts(self):
        earlier = {"drafts_by_kind": {"mtp": dict(offered=3, accepted=2)}}
        self.assertEqual(core.request_stats([earlier, {}])["drafts_by_kind"], earlier["drafts_by_kind"])
        self.assertNotIn("drafts_by_kind", core.request_stats([{}, {}]))

    def test_scrape_is_stable_while_a_new_request_finishes(self):
        totals = core.initial_totals(1.0)
        first = dict(prompt_ms=13, decode_ms=2, reused=3, generated=21,
                     drafts_by_kind={"lookup": {"offered": 12, "accepted": 7}})
        core.add_completed(totals, 55, 20, first)
        before = core.snapshot_totals(totals)
        core.add_completed(totals, 13, 6, first)
        self.assertEqual(before["drafts_by_kind"]["lookup"], {"offered": 12, "accepted": 7})
        self.assertEqual(totals["drafts_by_kind"]["lookup"], {"offered": 24, "accepted": 14})
        self.assertEqual(before["output_tokens"], 20)
        self.assertEqual(before["requests"], 1)
        self.assertEqual(totals["requests"], 2)
