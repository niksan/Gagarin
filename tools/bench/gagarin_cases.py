"""Prepare, run or grade the fixed Gagarin suites. See docs/gagarin/test-suites.md."""
import argparse
from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import gagarin_metrics as metrics
else:
    # Also support runpy.run_path and file-based imports outside the project.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gagarin_metrics as metrics

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "docs/gagarin/suites.json").read_bytes())
DATA = Path(os.environ.get("GAGARIN_BENCH_DATA", Path.home() / ".local/share/gagarin/benchmarks"))
MODELS = metrics.MODELS
RTX3090 = metrics.SAMPLING
SYSTEM = "Ты опытный Python-разработчик."
SUFFIX = ("\n\nНапиши решение на Python 3, только стандартная библиотека. В ответе дай один блок кода ```python "
          "с полной реализацией `{ep}` и нужными импортами. Без тестов и примеров запуска.")


def checked(folder, name):
    path = folder / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CATALOG["sha256"][name]:
            raise ValueError(f"{name}: SHA-256 mismatch, see docs/gagarin/test-suites.md")
    return path


def messages(task, template=None):
    if template is None:
        text = task["prompt"] + SUFFIX.format(ep=task["entry_point"])
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    text = template.replace("$DOC$", task["context"].strip()).replace("$Q$", task["question"].strip())
    for letter in "ABCD":
        text = text.replace("$C_" + letter + "$", task["choice_" + letter].strip())
    return [{"role": "user", "content": text}]


def load_cases(names, folder):
    cases = {}
    if set(names) & CATALOG["python"].keys():
        for file in ("high.json", "extra32.json"):
            for row in json.loads(checked(folder, file).read_bytes()):
                name = row["id"]
                if name in names:
                    if row["entry_point"] != CATALOG["python"][name]:
                        raise ValueError(f"{name}: wrong entry point")
                    cases[name] = (messages(row), row)
    lb = set(names) & CATALOG["longbench"].keys()
    if lb:
        template = checked(folder, "0shot.txt").read_text(encoding="utf-8")
        # Only parse selected records in the pinned pretty-printed 444 MiB array.
        by_index = {CATALOG["longbench"][name]["idx"]: name for name in lb}
        index = -1
        with checked(folder, "data.json").open(encoding="utf-8") as data:
            for line in data:
                if line.rstrip() == "  {":
                    index += 1
                    if index in by_index:
                        record = [line]
                elif index in by_index:
                    record.append(line)
                    if line.rstrip() in ("  },", "  }"):
                        name = by_index.pop(index)
                        row = json.loads("".join(record).rstrip().rstrip(","))
                        if row["_id"] != CATALOG["longbench"][name]["id"]:
                            raise ValueError(f"{name}: wrong LongBench ID")
                        cases[name] = (messages(row, template), row)
                        if not by_index:
                            break
    if missing := set(names) - cases.keys():
        raise ValueError(f"Missing cases: {sorted(missing)}")
    return {name: cases[name] for name in names}


def parameters(model):
    # The server may use the remaining context. The benchmark never caps the
    # completion or the reasoning budget, including during warmup.
    return dict(model=MODELS[model], stream=False, prefix_cache=False,
                reasoning_effort="high", seed=42, **RTX3090[model])


def request(model, suite, key, prompt):
    return dict(messages=prompt, **parameters(model))


def warmup(model):
    prompt = [{"role": "user", "content": "What is 37 times 19? Answer in digits only."}]
    return request(model, "common-3", "warm", prompt)


def reasoning_count(choice, usage, tokenizer):
    count = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if count is not None or tokenizer is None:
        return count
    message = choice["message"]
    text = message.get("reasoning_content") or message.get("reasoning")
    return len(tokenizer.encode(text, add_special_tokens=False).ids) if text else None


def add_client_options(parser, *, require_model=False):
    parser.add_argument("--model", choices=MODELS, required=require_model)
    parser.add_argument("--muse-tokenizer", type=Path, help="local tokenizer.json for counting Muse reasoning tokens")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--gpu", type=int, help="sample device-wide memory.used on this nvidia-smi index")


def muse_tokenizer(parser, args):
    if args.muse_tokenizer is None:
        return None
    if args.model != "muse":
        parser.error("--muse-tokenizer requires a live Muse run")
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(args.muse_tokenizer))


def check_client(parser, args):
    if not args.model or not 1 <= args.port <= 65535:
        parser.error("a live run requires --model and a port in 1..65535")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu requires a nonnegative device index")
    return muse_tokenizer(parser, args)


def start_run(args):
    if args.run:
        args.run.mkdir(mode=0o700, parents=True, exist_ok=False)
    run(warmup(args.model), args.port)


def run(body, port, tokenizer=None, gpu=None):
    # Never send the local corpus to a proxy, remote host or redirect.
    server = http.client.HTTPConnection("127.0.0.1", port, timeout=None)
    with closing(server), metrics.monitor_gpu(gpu) as samples:
        start = time.monotonic()
        server.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                       {"Content-Type": "application/json"})
        response = server.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local server returned HTTP {response.status}: {response.read(300)!r}")
        data = json.loads(response.read())
        wall = time.monotonic() - start
    if data.get("model") != body["model"]:
        raise ValueError(f"Expected {body['model']}, received {data.get('model')!r}")
    choice = data["choices"][0]
    content = choice["message"].get("content") or ""
    return {"content": content, "finish": choice["finish_reason"],
            "content_sha256": metrics.fingerprint(content), "message_sha256": metrics.fingerprint(choice["message"]),
            "think": reasoning_count(choice, data["usage"], tokenizer),
            "model": data.get("model"), "usage": data["usage"], "timings": data.get("timings"),
            "wall_s": wall, "parameters": {k: v for k, v in body.items() if k != "messages"}, **samples}


def prompt_hash(prompt):
    # Keep the original serialization so old runs can still be graded.
    return hashlib.sha256(json.dumps(prompt, ensure_ascii=False).encode()).hexdigest()


def private_file(path):
    return open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600))


def save_result(folder, suite, name, prompt, result):
    record = dict(result, id=name, suite=suite, messages_sha256=prompt_hash(prompt))
    with private_file(folder / (name + ".json")) as file:
        json.dump(record, file, ensure_ascii=False, indent=2)


def answer_letter(text):
    text = text.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", text) or re.search(r"The correct answer is ([A-D])", text)
    return match[1] if match else None


def solution(text, entry):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
    signature = re.compile(r"\b(def|class)\s+" + re.escape(entry) + r"\b")
    return next((block for block in reversed(blocks) if signature.search(block)), None)


def sandbox(task, code, seed=None):
    # No host execution fallback. The solution sees only the system runtime and the test file.
    name = task["entry_point"]
    if not name.isidentifier():
        raise ValueError("Invalid entry point")
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as output:
        file = Path(work) / "test.py"
        file.write_text(code + "\n\n" + task["tests"] + f'\n\ncheck({name})\nprint("PASS")\n', encoding="utf-8")
        env = {"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"}
        if seed is not None:
            env["PYTHONHASHSEED"] = str(seed)
        command = [
            "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--size", "16777216",
            "--tmpfs", "/tmp", "--ro-bind", str(file), "/test.py", "--chdir", "/tmp",
            "/usr/bin/prlimit", "--as=536870912:536870912", "--cpu=20:20", "--nproc=32:32",
            "--fsize=1048576:1048576", "--nofile=64:64", "--core=0:0", "--",
            "/usr/bin/python3", "-ISB" if seed is None else "-sPSB", "/test.py",
        ]
        try:
            proc = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                  stderr=subprocess.STDOUT, timeout=30)
        except subprocess.TimeoutExpired:
            return False
        output.seek(0)
        log = output.read(1048576)
        if log.startswith((b"bwrap:", b"prlimit:")):
            raise RuntimeError(log[:300].decode(errors="replace"))
        return proc.returncode == 0 and log.strip().splitlines()[-1:] == [b"PASS"]


def grade(task, result, strict):
    if result["finish"] != "stop":
        return False
    if "answer" in task:
        return answer_letter(result["content"]) == task["answer"]
    code = solution(result["content"], task["entry_point"])
    if not code or not sandbox(task, code):
        return False
    return not strict or all(sandbox(task, code, seed) for seed in range(16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=CATALOG["suites"])
    parser.add_argument("--data", type=Path, default=DATA)
    add_client_options(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="write messages to a new JSONL file")
    mode.add_argument("--run", type=Path, help="send to a local server and save responses in a new directory")
    mode.add_argument("--grade", type=Path, help="grade saved answers in bubblewrap and save grades.json")
    args = parser.parse_args()
    names = CATALOG["suites"][args.suite]
    if args.gpu is not None and not args.run:
        parser.error("--gpu requires --run")
    if args.muse_tokenizer and not args.run:
        parser.error("--muse-tokenizer requires a live Muse run")
    if not any((args.export, args.run, args.grade)):
        print(" ".join(names))
        return
    if args.run:
        tokenizer = check_client(parser, args)
    # All three models have long-context profiles. The running server validates actual tokenized input.
    try:
        cases = load_cases(names, args.data)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. See docs/gagarin/test-suites.md")
    if args.export:
        with private_file(args.export) as out:
            for name, (prompt, _) in cases.items():
                print(json.dumps({"id": name, "messages": prompt}, ensure_ascii=False), file=out)
        return
    if args.run:
        start_run(args)
    grades = {}
    for name, (prompt, task) in cases.items():
        if args.run:
            result = run(request(args.model, args.suite, name, prompt), args.port, tokenizer, args.gpu)
            save_result(args.run, args.suite, name, prompt, result)
            print(name, result["finish"], result["usage"]["completion_tokens"], flush=True)
        else:
            raw = (args.grade / (name + ".json")).read_bytes()
            result = json.loads(raw)
            if (result["id"], result["suite"], result["messages_sha256"]) != (name, args.suite, prompt_hash(prompt)):
                raise ValueError(f"{name}: different case, suite or prompt")
            ok = grade(task, result, args.suite == "python-40")
            print(name, "PASS" if ok else "FAIL", flush=True)
            grades[name] = dict(passed=ok, sha256=hashlib.sha256(raw).hexdigest())
    if args.grade:
        with tempfile.NamedTemporaryFile("w", dir=args.grade, delete=False) as report:
            json.dump(grades, report, indent=2)
        Path(report.name).replace(args.grade / "grades.json")
        passed = sum(entry["passed"] for entry in grades.values())
        print(f"Passed {passed}/{len(cases)}")
        return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
