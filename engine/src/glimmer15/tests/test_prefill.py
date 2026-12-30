"""CPU checks for the IQ3_S regression probe. No weights or GPU required."""
import io
import struct
import unittest

from check_prefill import LENGTHS, check_answer, check_parity, read_scores, prime_length, ring_edits


class PrefillChecks(unittest.TestCase):
    def test_boundaries(self):
        for width in (128, 256, 512):
            for delta in (0, 1, 16, 48, 64, 127):
                for n in (width - delta, width + delta):
                    self.assertIn(n, LENGTHS)

    def test_visible_answer(self):
        check_answer("42", {"content": "42.\n"}, 200008)
        check_answer("hi", {"content": "Привет! Чем могу помочь?"}, 200008)
        check_answer("who", {"content": "Я — ИИ-ассистент."}, 200008)
        for expected in ("hi", "who"):
            with self.assertRaises(AssertionError):
                check_answer(expected, {"content": "def main(): pass"}, 200008)
        with self.assertRaises(AssertionError):
            check_answer("who", {"content": "Исправляю ошибки в функции Python."}, 200008)
        for msg, end in [({"content": "42"}, 17), ({"content": "42\n42"}, 200008),
                         ({"content": "42", "tool_calls": [{}]}, 200008),
                         ({"content": "def main(): pass"}, 200008)]:
            with self.assertRaises(AssertionError):
                check_answer("42", msg, end)

    def test_padded_replay_crosses_bucket(self):
        for bucket in (512, 1024):
            for end in (bucket, bucket + 1):
                n = end - 63
                self.assertIn(n, LENGTHS)
                cached = prime_length(n, False)
                self.assertEqual(n - cached, 256 + 65)
                self.assertEqual(cached + 256 + 128, end)
                self.assertLessEqual(n + 16, bucket)
        self.assertIsNone(prime_length(5749, True))
        self.assertIsNone(prime_length(154, False))
        self.assertEqual(prime_length(154, True), 77)

    def test_ring_edits(self):
        rows = list(ring_edits(list(range(5749))))
        lengths = [len(ids) for ids, _ in rows]
        self.assertIn(4097, lengths)
        self.assertIn(2032, lengths)
        self.assertEqual(rows[0][1], 0)
        for previous, (ids, cached) in zip(lengths, rows[1:]):
            self.assertEqual(cached, min(previous, len(ids)-1))
            self.assertEqual(ids, list(range(len(ids))))
        self.assertTrue(any(x-y >= 2048 for x, y in zip(lengths, lengths[1:])))

    def test_audit_record(self):
        scores = struct.pack("<3f", 0.1, 2, -3)
        read_scores(io.BytesIO(scores), 1, 3)
        for chunk, anchor in [(scores[:-4], 1), (scores, 2),
                              (struct.pack("<3f", 1, 2, float("nan")), 1)]:
            with self.assertRaises(AssertionError):
                read_scores(io.BytesIO(chunk), anchor, 3)

    def test_different_scores_even_when_text_is_identical(self):
        a = dict(input_hash="input", output_hash="output", logits="scores")
        check_parity(a, a)
        for field in a:
            with self.assertRaisesRegex(AssertionError, field):
                check_parity(a, {**a, field: "different"})


if __name__ == "__main__":
    unittest.main()
