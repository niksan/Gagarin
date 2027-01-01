"""One near-window HTTP retrieval probe using the Gagarin benchmark settings."""
import argparse
import sys
import json
import os
from pathlib import Path

if __package__:
    from . import gagarin_cases as cases
else:
    # Also support runpy.run_path and file-based imports outside the project.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gagarin_cases as cases


KEY = "VAULT-738291"
WINDOWS = (262144, 524288)


def archive(model, ctx):
    # These row lengths were measured with the tokenizers in the model guides.
    # Report the server count, which includes the rendered chat template.
    records = (ctx - 2048) // (16 if model == "qwen4" else 10)
    text = "".join(
        f"Archive key is {KEY}.\n" if i == records // 2 else f"Record {i:06d} belongs to group {i % 37:02d}.\n"
        for i in range(records)
    )
    return [{"role": "user", "content": text + "\nReply with just the archive key."}]


def check(result, ctx):
    correct = result["finish"] == "stop" and result["content"].strip() == KEY
    full = ctx * 0.99 <= result["usage"]["prompt_tokens"] < ctx
    return correct, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=cases.MODELS, required=True)
    parser.add_argument("--muse-tokenizer", type=Path, help="local tokenizer.json for counting Muse reasoning tokens")
    parser.add_argument("--ctx", type=cases.metrics.parse_context, choices=WINDOWS, required=True,
                        help="window capacity in tokens or K units (256k or 512k)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--run", type=Path, help="also save the probe for gagarin_compare.py in a new directory")
    parser.add_argument("--gpu", type=int, help="sample device-wide memory.used on this nvidia-smi index")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port outside 1..65535")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu requires a nonnegative device index")
    tokenizer = cases.muse_tokenizer(parser, args)
    if args.run:
        os.umask(0o077)
        args.run.mkdir(parents=True, exist_ok=False)
    cases.run(cases.warmup(args.model), args.port)
    prompt = archive(args.model, args.ctx)
    result = cases.run(cases.request(args.model, "window", "archive", prompt), args.port, tokenizer, args.gpu)
    correct, full = check(result, args.ctx)
    result.update(window=args.ctx, near_window=full, correct=correct)
    if args.run:
        cases.save_result(args.run, "window", "archive", prompt, result)
    keys = ("window", "usage", "timings", "wall_s", "finish", "think", "near_window", "correct",
            "gpu", "gpu_peak_mib", "gpu_samples")
    print(json.dumps({key: result[key] for key in keys if key in result}, indent=2))
    return int(not (cases.metrics.uncached(result) and full and correct))


if __name__ == "__main__":
    raise SystemExit(main())
