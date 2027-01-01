"""Wire compatibility between server adapters and their distinct GEN dialects."""
import unittest

from serve.server import StrataEngine
from serve.server_parts.base import HOLD_KEY, KEEP_CKPT_KEY
from serve.server_parts.sampling import sampling_keys


class SamplingProtocol(unittest.TestCase):
    def test_wire_order_and_engine_specific_keys(self):
        req = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.01,
                   repetition_penalty=1.1, seed=42, loop_passes=2, strata_prefix={"tokens": 12},
                   strata_checkpoint=False, logprobs=True, allowed_token_ids=[8, 24],
                   experimental_speed_projection=False)
        req[HOLD_KEY] = (7, 0)
        req[KEEP_CKPT_KEY] = True
        common = " temperature=0.6 top_p=0.95 top_k=20"
        basic = common + " min_p=0.01 penalty_repeat=1.1 penalty_last_n=64 seed=42"
        self.assertEqual(sampling_keys(req, ling32=True), common + " seed=42")
        self.assertEqual(sampling_keys(req, hy4=True), basic)
        self.assertEqual(sampling_keys(req, inkling=True), basic + " pin=12 ckpt=0")
        self.assertEqual(sampling_keys(req, q4s=True), basic + " loop_passes=2")
        tail = " pin=12 logprobs=0 allowed=8,24 cvec=0"
        self.assertEqual(sampling_keys(req, split=True), basic + " hold=7:0 ckpt=0" + tail)
        self.assertEqual(StrataEngine.sampling_keys(req), basic + " hold=7:0 ckpt=0 loop_passes=2" + tail)

    def test_q4s_does_not_convert_booleans_to_numbers(self):
        req = dict(temperature=True, seed=True, top_p=False, top_k=False, min_p=True,
                   presence_penalty=True, loop_passes=True)
        self.assertEqual(sampling_keys(req, q4s=True), "")

    def test_empty_defaults_and_bounded_top_k(self):
        self.assertEqual(StrataEngine.sampling_keys({}), "")
        for options in ({}, {"ling32": True}, {"q4s": True}):
            self.assertEqual(sampling_keys({"top_k": 0}, **options), " top_k=64")
            self.assertEqual(sampling_keys({"top_k": -1}, **options), "")

    def test_only_accepted_tuning_keys_cross_the_boundary(self):
        tune = dict(pcie_frac=0.5, spec_min_p=-1, prefill_pipe=2048, aux_cpus=False)
        self.assertEqual(sampling_keys({"strata_tune": tune}), " pcie_frac=0.5 pipe=2048.0 aux_cpus=0")
