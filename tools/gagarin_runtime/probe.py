"""One local, isolated server run for prefill calibration."""
from contextlib import closing, suppress
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time

if __package__ == "tools.gagarin_runtime":
    from ..bench import gagarin_cases as cases, gagarin_metrics as metrics, gagarin_window as window
else:
    from bench import gagarin_cases as cases, gagarin_metrics as metrics, gagarin_window as window


_HOST = "127.0.0.1"
_STARTUP_SECONDS = 180
_CHUNK = {
    "qwen4": re.compile(rb"strata prefill: chunk ([1-9][0-9]{0,8}) tokens\b"),
    "nemo": re.compile(rb"\[pp-pool\] prefill chunk ([1-9][0-9]{0,8}) \(super "),
}


def _logged_block(model, path):
    """The native log reports individual chunks, including shorter tails."""
    try:
        with path.open("rb") as stream:
            return max((int(m[1]) for line in stream for m in _CHUNK[model].finditer(line)), default=None)
    except OSError:
        return None


def _option(cmd, flag):
    indices = [i for i, arg in enumerate(cmd) if arg.split("=", 1)[0] == flag]
    if len(indices) != 1 or cmd[indices[0]] != flag or indices[0] + 1 >= len(cmd):
        raise ValueError(f"expected a single {flag} with a value")
    return indices[0] + 1


def _wait(proc, port, model):
    deadline = time.monotonic() + _STARTUP_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"calibration server exited during startup ({proc.returncode})")
        try:
            with closing(http.client.HTTPConnection(_HOST, port, timeout=1)) as server:
                server.request("GET", "/v1/models")
                response = server.getresponse()
                if response.status == 200:
                    models = json.loads(response.read(65536))["data"]
                    if models:
                        if models[0]["id"] != cases.MODELS[model]:
                            raise ValueError("unexpected calibration model")
                        return
                elif response.status != 503:
                    raise RuntimeError(f"calibration server returned HTTP {response.status}")
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.25)
    raise RuntimeError("calibration server startup timed out")


def _stop(proc):
    # start_new_session makes the server PID our own process group ID. The
    # runner can outlive its HTTP parent even after a successful wait().
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _request(body, port):
    result = cases.run(body, port)
    if not result["content"].strip() or result["finish"] != "stop" or not metrics.uncached(result):
        raise ValueError("expected a complete, nonempty, uncached calibration response")
    return result


def _samples(model, port, context):
    _request(cases.warmup(model), port)
    rows = []
    for index, size in enumerate((8192, min(context, 32768)), 1):
        name = f"archive-{index}-{size}"
        prompt = window.archive(model, size)
        prompt[0]["content"] = name + "\n" + prompt[0]["content"]
        body = cases.request(model, "window", name, prompt)
        result = _request(body, port)
        measured = metrics.measurement(result)
        if measured["n"] + measured["out"] > context:
            raise ValueError("calibration response exceeds the context window")
        block = result["timings"].get("prefill") if model == "muse" else None
        rows.append(dict(case=name, input_hash=metrics.fingerprint(body),
                         output_hash=result["message_sha256"], cached=0, finish=result["finish"],
                         block=block if type(block) is int and block > 0 else None,
                         passed=result["content"].strip() == window.KEY, **measured))
    return rows


def measure(model, cmd, cfg, context) -> list[dict]:
    """Run a warmup and two synthetic archive requests. Never persist responses."""
    if not callable(getattr(os, "killpg", None)) or getattr(signal, "SIGKILL", None) is None:
        raise RuntimeError("calibration requires POSIX process groups to stop the server and its runner")
    if model not in cases.MODELS or type(context) is not int or context < 8192:
        raise ValueError("calibration requires a supported model and at least 8192 context tokens")
    command = list(cmd)
    if command[_option(command, "--host")] != _HOST:
        raise ValueError("calibration requires a loopback server")
    with socket.socket() as sock:
        sock.bind((_HOST, 0))
        port = sock.getsockname()[1]
    command[_option(command, "--port")] = str(port)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile(dir=tmp) as log:
        server_log = Path(tmp) / "server.log"
        if cfg is not None:
            path = Path(tmp) / "runner.json"
            data = dict(cfg.data, host=_HOST, port=port, log=str(server_log))
            with cases.private_file(path) as output:
                json.dump(data, output)
            command[_option(command, "--config")] = str(path)
        elif any(arg.split("=", 1)[0] == "--config" for arg in command):
            raise ValueError("missing calibration configuration")
        env = dict(os.environ, STRATA_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   NO_PROXY="*", no_proxy="*")
        proc = subprocess.Popen(command, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait(proc, port, model)
            rows = _samples(model, port, context)
        except (KeyError, TypeError, IndexError, AttributeError, OverflowError, http.client.HTTPException) as exc:
            raise ValueError("malformed calibration response") from exc
        finally:
            _stop(proc)
        if model in _CHUNK:
            # These runners do not associate log lines with individual requests.
            block = _logged_block(model, server_log)
            for row in rows:
                row["block"] = block
        return rows
