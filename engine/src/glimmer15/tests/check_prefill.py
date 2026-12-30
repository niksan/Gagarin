"""Compare IQ3_S prefill, first-token logits and complete answers on one GPU."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
from array import array
from pathlib import Path

from check_context import ChatFormat
from check_reuse import digest


QUESTION = "Привет! Сколько будет 17 + 25? Ответь только числом."
LENGTHS = {128, 256, 512, 1024, 2048, 2409, 3589, 4096, 4409, 5729, 5749, 5783,
           5999, 6002, 6013, 6168, 7002, 8192, 16384, 177, 193, 305, 321, 384,
           640, 641, 769, 832, 897}
LENGTHS.update(n + sign * delta for n in (128, 256, 512)
               for delta in (1, 16, 48, 64, 127) for sign in (-1, 1))
CROSSINGS = {449, 450, 961, 962}
LENGTHS.update(CROSSINGS)
MODES = {"standard": [], "padded": [], "fast": ["--fast-prefill"],
         "adaptive": ["--adaptive-prefill"]}


def prime_length(n, extended):
    # Leave a 256-row block followed by 65 rows. Padding those to 128
    # ends exactly at the bucket boundary or one row beyond it.
    if n in CROSSINGS:
        return n - 321
    if extended and n < 384:  # Too short to have a prompt checkpoint.
        return n // 2
    return None


def read_scores(stream, anchor, vocab=202048):
    raw = stream.read(vocab * 4)
    assert len(raw) == vocab * 4, "incomplete first-token logits"
    scores = array("f", raw)
    assert all(map(math.isfinite, scores)), "non-finite scores"
    assert scores.index(max(scores)) == anchor, "wrong first token"
    return hashlib.sha256(raw).hexdigest()


def check_parity(reference, actual):
    for field in ("input_hash", "logits", "output_hash"):
        assert reference[field] == actual[field], (field, reference[field], actual[field])


def check_answer(expected, message, last):
    text = (message.get("content") or "").strip().lower()
    assert last in (200001, 200008), "no stop token"
    assert text and not message.get("tool_calls"), "missing answer or unexpected tool call"
    if expected == "hi":
        assert any(word in text for word in ("привет", "здравств", "добрый", "помочь")), text[:120]
    elif expected == "who":
        assert re.search(r"ассистент|помощник|модель|интеллект|\bии\b", text), text[:120]
    else:
        assert text.strip(".! ") in expected.split("|"), (expected, text[:120])


def fixtures(fmt, full):
    """Build once for all profiles. The 277-row case is not adjusted for length."""
    rng = random.Random(19)
    rows = [" ".join(str(rng.randint(10, 99)) for _ in range(10)) for _ in range(1000)]

    def encode(*messages):
        return fmt.encode(list(messages), "medium", date="2026-12-30")

    def user(text):
        return dict(role="user", content=text)

    def table(count, question=QUESTION, extra=0):
        system = ("You are a helpful multilingual assistant. The following table is for reference only.\n"
                  + "\n".join(rows[:count]) + " data" * extra
                  + "\nAnswer the user directly, in their language. No need to mention the table.")
        return encode(dict(role="system", content=system), user(question))

    def tokens(text):
        return fmt.tok.encode(text, add_special_tokens=False).ids

    bare = encode(user(QUESTION))
    shortest = len(table(1))

    def exact(n):
        if n == 1:  # KV cannot be reused when the entire input is a single token.
            return bare[-1:]
        if n < len(bare):
            # The stock system preamble alone exceeds 128 tokens. Keep the
            # complete question and generation header in a compact token probe.
            head = tokens("<|begin_of_text|><|start|>system<|message|>Answer the question. Ignore this table:\n")
            tail = tokens("<|eot|><|start|>user<|message|>" + QUESTION + "<|eot|><|start|>assistant")
            filler = tokens(rows[0] + "\n") * 10
            return head + filler[:n - len(head) - len(tail)] + tail
        if n < shortest:
            return bare[:4] + tokens(" ") * (n - len(bare)) + bare[4:]
        count = max(1, (n - 200) // 20)
        while count > 1 and len(table(count)) > n:
            count -= 1
        while count < len(rows) and len(table(count + 1)) <= n:
            count += 1
        return table(count, extra=n - len(table(count)))

    yield "table277", table(277), "42"
    for n in sorted(LENGTHS if full else (321, 385, 450, 512, 5749)):
        ids = exact(n)
        assert len(ids) == n, (n, len(ids))
        yield f"n{n}", ids, "42"
    for label, question, expected in (
        ("hi", "привет", "hi"),
        ("who", "ты кто?", "who"),
        ("snow", "Какого цвета снег? Ответь одним словом.", "белый|белого"),
        ("minus", "Сколько будет 36 минус 9? Ответь только числом.", "27"),
    ):
        yield label + "-long", table(277, question), expected
        if full:
            yield label + "-short", encode(user(question)), expected
    yield "dialog", encode(user("Запомни код 7391 и ответь только словом «да»."),
                           dict(role="assistant", content="Да"),
                           user("Какой код я просил запомнить? Ответь только числом.")), "7391"


def ring_edits(document):
    """Grow, repeat and roll back past a complete 2048-row draft ring."""
    previous = 0
    for n in (4095, 4096, 4097, 4201, 4097, 2032, 2081, 2239, 2593, 2500,
              2575, 2576, 2592, 4111, 4128, 4201, 4610, 4750, 4750):
        yield document[:n], min(previous, n - 1)
        previous = n


def check_ring(request, document, mode):
    # These are incomplete table fragments, so compare raw predictions,
    # including the results after a speculative round writes rejected rows.
    for temp in (0, 1):
        for i, (ids, expected_hit) in enumerate(ring_edits(document)):
            row = request(ids, temp, i != 0, 1 if i % 4 == 1 else 32)
            assert row["cached_tokens"] == expected_hit, (mode, i, expected_hit, row["cached_tokens"])
            record = dict(mode=mode, label=f"ring-{i}", n=len(ids), temperature=temp,
                          cached=expected_hit, logits=row["logits"], input_hash=digest(ids),
                          output_hash=digest(row["ids"]), setup_s=row["setup_s"], pp_s=row["pp_s"])
            print(json.dumps(record), flush=True)
            yield record


def run_mode(args, fmt, cases, capacity, mode, audit):
    cmd = [args.runner, args.model_dir, "--serve-stdio", "--capacity", str(capacity),
           "--gpus", "1", "--gguf", args.gguf, "--draft-gguf", args.draft_gguf,
           "--kv-type", "int8", "--fast-tree-attention", "--draft-pair-scale", "0.5",
           *MODES[mode]]
    env = dict(os.environ, GLIMMER_CHUNK="1024", GLIMMER_PREFILL="256",
               GLIMMER_PP_PAD="0" if mode == "standard" else "1", GLIMMER_STDIO_LOGITS=str(audit))
    env.pop("GLIMMER_PP_LIMIT", None)
    env["GLIMMER_BUCKETS"] = "1"
    audit.write_bytes(b"")
    extended = capacity > 262144
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as proc:
        def request(ids, temperature, reuse, budget):
            req = dict(ids=ids, temperature=temperature, seed=19, top_k=64, top_p=0.95,
                       reuse=reuse, max_tokens=budget)
            offset = audit.stat().st_size
            print(json.dumps(req), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{mode} runner exited at n={len(ids)}, reuse={reuse}, temperature={temperature}")
            result = json.loads(line)
            assert "error" not in result, result
            # GLIMMER_STDIO_LOGITS appends one float32 vector per greedy request.
            # Ignore all earlier records, including the priming requests.
            result["logits"] = None
            if not temperature:
                with audit.open("rb") as stream:
                    stream.seek(offset)
                    result["logits"] = read_scores(stream, result["ids"][0])
            return result

        try:
            ready = json.loads(proc.stdout.readline())
            assert ready["capacity"] == capacity
            if args.ring_edits:
                document = next(ids for name, ids, _ in cases if name == "n5749")
                yield from check_ring(request, document, mode)
                return
            for temp in (0, 1):
                for label, ids, expected in cases:
                    n = len(ids)
                    if extended:
                        # reuse=False disables checkpoint *writes* as well as reads.
                        request([44], 0, False, 1)
                    for warm in (False, True):
                        if warm and n == 1:
                            continue
                        prefix = prime_length(n, extended) if warm else None
                        if prefix:
                            # The one generated token has no KV entry yet.
                            request(ids[:prefix], 0, True, 1)
                        row = request(ids, temp, extended or warm, 1 if n == 1 else 1024)
                        out = row["ids"]
                        cached = row["cached_tokens"]
                        assert row["n"] == n and 0 <= cached < n and bool(cached) == warm, (label, cached)
                        if prefix:
                            assert cached == prefix, (label, cached, prefix)
                        assert row["fast_tree_attention"] and row["draft_pair_scale"] == 0.5
                        assert bool(row.get("adaptive_prefill")) == (mode == "adaptive")
                        assert bool(row.get("sample_dflash")) == bool(temp)
                        message = fmt.decode(out) if n > 1 else {}
                        record = dict(mode=mode, capacity=capacity, label=label, n=n, temperature=temp,
                                      cached=cached, width=row["prefill"], wide_pad=row.get("prefill_pad"),
                                      input_hash=digest(ids), logits=row["logits"], first=out[0],
                                      output_hash=digest(out), tokens=len(out), pp_s=row["pp_s"],
                                      seconds=row["seconds"], answer=(message.get("content") or "")[:160])
                        print(json.dumps(record, ensure_ascii=False), flush=True)
                        if n > 1:
                            check_answer(expected, message, out[-1])
                        yield record
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
            proc.wait(timeout=45)
            assert proc.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("runner", "model-dir", "gguf", "draft-gguf"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--capacity", type=int, nargs="+", choices=(131072, 524288), default=[524288])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ring-edits", action="store_true", help="Compare dense GPU ring restoration after edits (128K)")
    group.add_argument("--full", action="store_true", help="Include the length sweep and short chat cases")
    group.add_argument("--crossings", action="store_true", help="Only test padding across 512 and 1024 positions")
    parser.add_argument("--compare", nargs="+", choices=list(MODES)[1:], default=list(MODES)[1:],
                        help="Profiles to compare with unpadded standard prefill")
    args = parser.parse_args()
    if args.ring_edits:
        args.capacity = [131072]
    fmt = ChatFormat(args.model_dir)
    cases = list(fixtures(fmt, args.full or args.crossings))
    if args.crossings:
        cases = [case for case in cases if len(case[1]) in CROSSINGS]
    with tempfile.TemporaryDirectory() as tmp:
        for capacity in args.capacity:
            baseline = {}
            for mode in ["standard", *args.compare]:
                for record in run_mode(args, fmt, cases, capacity, mode, Path(tmp) / "scores.f32"):
                    key = record["label"], record["temperature"]
                    # The ring test follows the same edits with full restores. Other
                    # tests compare to cold, unpadded standard prefill.
                    if mode == "standard" and (args.ring_edits or not record["cached"]):
                        baseline[key] = record
                    else:
                        check_parity(baseline[key], record)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable regression checks")
    main()
