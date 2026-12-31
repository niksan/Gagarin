"""Bridge Strata 0.2.46's single-slot GEN protocol to the fork's native GGUF runner."""
import json
import os
from pathlib import Path
import re
import subprocess
import threading

MODEL = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
DRAFT = "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
RUNNER = Path(__file__).resolve().with_name("niksan-sm86.exe")


def supported_gpu(env):
    try:
        # Only the single-GPU 24 GiB Ampere profile has been qualified here.
        smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
        rows = subprocess.check_output(
            [str(smi), "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True, timeout=6, creationflags=subprocess.CREATE_NO_WINDOW,
            stderr=subprocess.DEVNULL).strip().splitlines()
        name, sm, mib, driver = (v.strip() for v in rows[0].split(","))
        return (len(rows)==1 and "RTX 3090" in name and sm=="8.6" and int(mib)>=24000
                and int(driver.split(".")[0])>=580 and env.get("CUDA_VISIBLE_DEVICES","0")=="0")
    except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError):
        return False


def command(args, env):
    env = env or os.environ
    if env.get("STRATA_NIKSAN_SM86") == "0" or not RUNNER.is_file():
        return None
    if len(args)%2:
        return None
    flags = dict(zip(args[::2], args[1::2]))
    if len(flags)*2!=len(args) or set(flags)-{
        "--model", "--draft", "--ctx", "--max-context", "--max-ctx", "--gpus", "--parallel", "--kv"}:
        return None
    target, draft = Path(flags.get("--model","")), Path(flags.get("--draft",""))
    if (target.name!=MODEL or draft.name!=DRAFT or not target.is_file() or not draft.is_file()
            or flags.get("--parallel","1")!="1" or flags.get("--gpus","1")!="1"
            or flags.get("--kv","auto") not in {"auto","q8_0","int8"}):
        return None
    ctx = [flags[k] for k in ("--ctx","--max-ctx","--max-context") if k in flags]
    if len(ctx)!=1 or not ctx[0].isdigit() or not 4096 <= int(ctx[0]) <= 524288:
        return None
    if not str(target).isascii() or not str(draft).isascii() or not supported_gpu(env):
        return None
    cmd = [str(RUNNER), ".", "--serve-stdio", "--gpus", "1", "--capacity", ctx[0],
            "--gguf", str(target), "--draft-gguf", str(draft), "--kv-type", "int8",
            "--draft-pair-scale", "0.5", "--fast-tree-attention"]
    if env.get("STRATA_NIKSAN_ADAPTIVE") != "0":
        cmd.append("--adaptive-prefill")
    return cmd


_ID_CHARS = str.maketrans("", "", "0123456789,")


def request(line, capacity):
    """Translate GEN to the compact IDs-first JSON read by the native runner."""
    header, tokens = line.rsplit(None, 1)
    _, limit, *params = header.split()
    # Control already sends decimal IDs separated by commas. Only splice a
    # canonical array body. The runner checks each ID against its vocabulary.
    if (tokens.translate(_ID_CHARS) or tokens.startswith(",") or tokens.endswith(",")
            or ",," in tokens or re.search(r"(?:^|,)0[0-9]", tokens)):
        raise ValueError("Invalid Muse token IDs")
    count = tokens.count(",") + 1
    budget = min(int(limit), capacity-count-16)
    if budget < 1:
        raise ValueError("Muse needs 16 context positions for draft verification")
    req = dict(max_tokens=budget, temperature=0, top_p=1.0, top_k=0, min_p=0,
               stream=True, feedback=True, reuse=True)
    for param in params:
        key, _, val = param.partition("=")
        if key in ("seed","top_k"):
            req[key]=int(val)
        elif key in ("temperature","top_p","min_p"):
            req[key]=float(val)
        elif key=="cache_prompt":
            req["reuse"]=val!="0"
        else:
            raise ValueError("Unsupported sm86 request parameter: "+key)
    options = json.dumps(req, separators=(",", ":"), allow_nan=False)
    return '{"ids":[' + tokens + '],' + options[1:]


class Protocol:
    """Keep the original Popen and its job, timeouts and shutdown semantics."""
    def __init__(self, process, adaptive):
        self.adaptive = adaptive
        self.input, self.output = process.stdin, process.stdout
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.capacity = 0

    def send(self, line):
        with self.lock:
            self.input.write(line+"\n")
            self.input.flush()

    def write(self, text):
        for line in text.splitlines():
            if line.startswith("GEN "):
                self.cancel.clear()
                self.send(request(line, self.capacity))
            elif line=="STOP":
                self.cancel.set()
            elif line=="QUIT":
                self.cancel.set()
                self.send("QUIT")
            else:
                raise ValueError("Unsupported sm86 command")
        return len(text)

    def flush(self):
        pass

    def close(self):
        self.input.close()

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.lines)

    def responses(self):
        try:
            for raw in self.output:
                row=json.loads(raw)
                if row.get("ready"):
                    self.capacity=int(row["capacity"])
                    yield f"INFO arch=muse-glimmer engine=niksan-sm86 kv=int8 batch_slots=1 fast_tree_attention=1 adaptive_prefill={int(self.adaptive)} draft_pair_scale=0.5\n"
                    yield f"READY {self.capacity} stop\n"
                elif "delta" in row:
                    for token in row["delta"]:
                        yield f"T {int(token)}\n"
                    self.send("stop" if self.cancel.is_set() else "next")
                elif "error" in row:
                    yield "ERR "+str(row["error"])+"\n"
                else:
                    ids=row["ids"]
                    end="cancel" if self.cancel.is_set() else "stop" if ids and ids[-1] in (200001,200008) else "length"
                    if not (row.get("fast_tree_attention") and bool(row.get("adaptive_prefill")) == self.adaptive
                            and row.get("draft_pair_scale")==0.5):
                        yield "ERR unexpected Muse optimization profile\n"
                        continue
                    yield (f"DONE {len(ids)} {row['n']} {row['pp_s']*1000:.3f} {row['seconds']*1000:.3f}"
                           f" {end} 0 0 {row['cached_tokens']} rounds={row['rounds']}\n")
        except (OSError, ValueError, KeyError, TypeError):
            return
        finally:
            self.output.close()


def start(popen, exe, args, **kwargs):
    cmd=command(args,kwargs.get("env")) if Path(exe).name.lower()=="strata-glimmer.exe" else None
    if not cmd:
        return popen("the Strata engine",[exe,"--serve",*args],**kwargs)
    env=dict(kwargs.get("env") or os.environ)
    adaptive = "--adaptive-prefill" in cmd
    # Match the profiles in check_prefill.py. The adaptive runner raises the
    # batch size to 512 and schedules smaller blocks around cache boundaries.
    env.update(GLIMMER_CHUNK="1024", GLIMMER_PREFILL="256", GLIMMER_PP_PAD=str(int(adaptive)))
    env.pop("GLIMMER_PP_LIMIT", None)
    kwargs["env"]=env
    log=kwargs.get('stderr')
    if hasattr(log,"write"):
        mode = "adaptive" if adaptive else "standard"
        log.write(f"[niksan] Muse sm86: INT8 KV, DFlash-2, pair scale 0.5, fast tree attention, {mode} prefill\n")
        log.flush()
    process=popen("niksan Muse sm86",cmd,**kwargs)
    protocol=Protocol(process, adaptive)
    protocol.lines=protocol.responses()
    process.stdin=protocol
    process.stdout=protocol
    return process
