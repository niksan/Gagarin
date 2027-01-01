"""One near-window HTTP retrieval probe using the Gagarin benchmark settings."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import gagarin_cases as cases
else:
    import gagarin_cases as cases


KEY = "VAULT-738291"


def archive(model, ctx):
    # These row lengths were measured with the tokenizers in the model guides.
    # Report the server count, which includes the rendered chat template.
    records = (ctx - 2048) // (16 if model == "qwen4" else 10)
    text = "".join(
        f"Archive key is {KEY}.\n" if i == records // 2 else f"Record {i:06d} belongs to group {i % 37:02d}.\n"
        for i in range(records)
    )
    return [{"role": "user", "content": text + "\nReply with just the archive key."}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=cases.MODELS, required=True)
    parser.add_argument("--muse-tokenizer", type=Path, help="local tokenizer.json for counting Muse reasoning tokens")
    parser.add_argument("--ctx", type=int, choices=(262144, 524288), required=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port outside 1..65535")
    tokenizer = cases.muse_tokenizer(parser, args)
    cases.run(cases.warmup(args.model), args.port)
    prompt = archive(args.model, args.ctx)
    result = cases.run(cases.request(args.model, "window", "archive", prompt), args.port, tokenizer)
    usage = result["usage"]
    timings = result["timings"] or {}
    hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if hits is None:
        hits = timings.get("cache_n")
    if hits is None:
        hits = timings.get("cached_tokens")
    correct = result["finish"] == "stop" and result["content"].strip() == KEY
    full = args.ctx * 0.99 <= usage["prompt_tokens"] < args.ctx
    print(json.dumps({"window": args.ctx, "usage": usage, "timings": result["timings"],
                      "wall_s": result["wall_s"], "finish": result["finish"],
                      "think": result["think"], "near_window": full, "correct": correct}, indent=2))
    return int(not (hits == 0 and full and correct))


if __name__ == "__main__":
    raise SystemExit(main())
