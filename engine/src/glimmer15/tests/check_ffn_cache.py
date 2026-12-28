"""Optional one-GPU regression for staged GGUF weights, layout changes and prompt reuse."""
import argparse
import json
from pathlib import Path
import subprocess

from check_context import ChatFormat


def check(args, inputs, optimized):
    cmd = [args.runner, args.model_dir, "--serve-stdio", "--capacity", "262144",
           "--gguf", args.gguf, "--draft-gguf", args.draft_gguf, "--kv-type", "int8",
           "--fast-tree-attention", "--adaptive-prefill", "--draft-pair-scale", "0.5",
           "--host-ffn-layers", str(args.host_ffn_layers)]
    if optimized:
        cmd.extend(["--bounded-prefix", "--ffn-cache-until", "8192"])
        if args.overlap_ffn:
            cmd.append("--overlap-ffn")
        if args.mapped_draft_tables:
            cmd.append("--mapped-draft-tables")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        assert json.loads(proc.stdout.readline())["capacity"] == 262144

        def ask(ids, count, reuse=True):
            params = dict(ids=ids, temperature=1., top_k=64, top_p=0.95, seed=42,
                          max_tokens=count, reuse=reuse)
            print(json.dumps(params), file=proc.stdin, flush=True)
            out = json.loads(proc.stdout.readline())
            assert out["sample_dflash"] and out["fast_tree_attention"] and out["adaptive_prefill"]
            assert out["n"] == len(ids)
            if not reuse:
                assert not out["cached_tokens"]
            return out["ids"], out["cached_tokens"]

        try:
            # At 8176 rows the prompt plus one tree fits. Subsequent
            # rounds must expand KV and recapture before writing past 8192.
            small, crossing, expanded = inputs
            start, _ = ask(small, 16)
            reply, _ = ask(crossing, 96)
            assert len(reply) > 17, "fixture did not cross the layout boundary"
            # Move back to compact mode on a shared prefix, then expand
            # again with a fresh prompt and a four-row continuation.
            again, _ = ask(small, 16)
            assert start == again
            previous, _ = ask(expanded, 64)
            assert len(previous) == 64, "fixture stopped early"
            continuation = expanded + previous + [99, 55, 33]
            warm, cached = ask(continuation, 88)
            assert cached == (len(continuation) - 4 if optimized else len(expanded))
            cold, _ = ask(continuation, 88, False)
            assert warm == cold, "cached continuation differs from cold prefill"
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.wait(timeout=45)
    assert proc.returncode == 0
    return start, reply, previous, warm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "model-dir", "gguf", "draft-gguf"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host-ffn-layers", type=int, default=5)
    parser.add_argument("--overlap-ffn", action="store_true")
    parser.add_argument("--mapped-draft-tables", action="store_true")
    args = parser.parse_args()
    fmt = ChatFormat(args.model_dir)
    text = "".join(f"Observation {i} has value {i * 7}.\n" for i in range(2500))
    text += "Explain the pattern in detail, then list the next 100 observations."
    ids = fmt.encode([dict(role="user", content=text)], "high", date="2026-12-27")
    inputs = [ids[:n - 256] + ids[-256:] for n in (4096, 8176, 8960)]
    baseline = check(args, inputs, False)
    assert check(args, inputs, True) == baseline, "staging changed the output tokens"
    print("All token IDs match across layout changes and cached continuations.")


if __name__ == "__main__":
    main()
