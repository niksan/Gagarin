# Compare raw logits

Use `bench/quality_metrics.py` to locate changes between two runs on the same
input token IDs in the same order. It runs on CPU with Python 3.10+ and the
standard library. Keep existing byte and token checks. Even a constant shift
of every logit in a row changes the bytes while leaving TV and KL at zero.

For Muse, point [`GLIMMER_STDIO_LOGITS`](../engine/src/glimmer15/runner/README.md)
at a fresh file for each run. The runner appends 202048 first-token scores
per greedy request. Count warm-ups too. Set `--expect-rows` to the known
total to catch missing complete rows in both files. For example, for 149
requests including warm-ups, run

```sh
python bench/quality_metrics.py --ref baseline.bin --cand candidate.bin \
    --expect-rows 149 --require-identical
```

For Qwen4 or other raw dumps, pass `--vocab` with the exact number of scores
per row. Both files must contain only full rows of little-endian float32,
with identical token ordering. These files have no header or input IDs.
Check alignment separately. Finish writing both files before comparing them.

## Read the JSON

- `different_rows` counts rows with any byte difference. `first_difference`
  and `worst_tv` give zero-based row and token IDs for the first changed row
  and the changed row with the largest TV. Ties use the first row. Both
  fields are null for identical files.
- `tv_mean` and `tv_max` summarize total variation, half the sum of absolute
  probability differences after softmax. `cvar1` and `cvar10` average the
  largest 1% and 10% of row TVs, rounding the row count up.
- `kld_mean` averages KL(reference ‖ candidate) in nats.
- `flips` counts changes to the most likely token. Ties use the lowest
  token ID. `argmax_agreement` is the fraction unchanged.
- `confident_flips` counts flips with a reference top-two logit gap of at
  least 1 nat. `confident_flips_p90` counts flips with reference top
  probability at least 0.90. These counts can overlap.

By default, valid comparisons return 0. Set any of `--max-tv-mean`,
`--max-cvar1`, `--max-cvar10`, `--max-kld-mean`, `--max-flips` and
`--max-confident-flips` to enforce inclusive upper bounds. The last flag
uses the 1 nat rule. Exceeding any bound or failing `--require-identical`
returns 1 with the report. Bad arguments, unreadable, empty, partial or
unequal-length files, NaNs and either infinity return 2.

Run `python bench/test_quality_metrics.py` for the CPU tests.

Adapted from [Tundra by Alexey Fateev (alesha-pro), ae38e0d2c](https://github.com/alesha-pro/Tundra/blob/ae38e0d2c5fcbb6c278d7880aea4a0acafd00738/bench/quality_metrics.py)
under the [MIT license](../LICENSE). Copyright (c) 2026 Niko1221 and the
Strata contributors. Copyright (c) 2026 Alexey Fateev (alesha-pro).
