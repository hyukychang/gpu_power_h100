"""Two workloads at once, one per GPU, captured as one cell (the mixed-signal test).

    uv run --no-sync python scripts/pair.py --seconds 60 \
        --gpu0 '--model gpt2 --mode training --batch 8 --seq 256 --precision fp16 --mem-gib 90' \
        --gpu1 '--model qwen2.5_0.5b --mode inference --batch 64 --seq 128 --precision fp16 \
                --new-tokens 64 --prefill-logits all --inputs prompt --mem-gib 90'
    ... --gpu1 idle          leave that GPU idle (a single-GPU reference cell)

The clamp reads the 12 V cables of both cards, so the trace is the sum of both
GPUs. The question this answers: from that sum alone, is training running on
either GPU?

Each non-idle GPU gets its own scripts/workload.py process with the given
arguments plus --gpu N, and with the timing taken over by this script:

    1. both load and warm up in parallel, then wait (--ready-file / --go-file)
    2. with every GPU idle, this script plays the signature bursts on GPU 0 and
       holds --idle-before, exactly as a single-workload cell does
    3. one go file starts every workload's measured region at the same moment;
       --seconds later a stop file ends it (each finishes its current step)
    4. --idle-after of idle, then exit

What ran with what is recorded in workload.log (stdout), so the capture-host
folder of every cell says it on its own:

    <t> pair config {json}       both GPUs' state (idle / inference / training),
                                 model, batch, seq, full workload arguments, and
                                 the cell label (combo, any_training, n_training)
    <t> gpus map <idx>, <uuid>   which uuid in the process lists is which GPU
    <t> gpus before|during|after nvidia-smi: per-GPU power/util/memory and the
                                 compute processes; "during" is taken 3 times
                                 inside the measured region, the proof that both
                                 GPUs were loaded as the config says
    <t> pair child gpu<N> pid=.. one line per started workload
    g<N> <t> ...                 every line of GPU N's workload.py, prefixed so
                                 the cell's own timeline is not mixed with it
    <t> burst / phase / measure  this cell's timeline (what check_sweep and the
                                 classifiers read); measure = the overlap of
                                 every workload's measured region
    <t> summary {json}           the config again, plus each GPU's own summary

Any workload failing (OOM, ...) stops the others and exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workload  # noqa: E402

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()
_log = workload.log


def log(msg: str, t: float | None = None) -> None:
    """workload.log, serialized with the relay threads so lines never interleave."""
    with LOCK:
        _log(msg, t)


workload.log = log  # gpu_snapshot logs through it too
gpu_snapshot = workload.gpu_snapshot
SHORT = {"idle": "idle", "inference": "inf", "training": "train"}


def describe(spec: str) -> dict:
    """State, model and shape of one GPU's workload arguments ('idle' = none)."""
    if spec.strip() == "idle":
        return dict(state="idle", model=None, batch=None, seq=None, args="")
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", default="inference")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--precision", default="bf16")
    p.add_argument("--gpu")
    k, _ = p.parse_known_args(shlex.split(spec))
    if k.gpu is not None:
        raise SystemExit("leave --gpu out of --gpu0/--gpu1: pair.py sets it")
    return dict(state=k.mode, model=k.model, batch=k.batch, seq=k.seq, precision=k.precision, args=spec)


def relay(tag: str, stream, sink: list) -> None:
    for line in stream:
        line = line.rstrip("\n")
        sink.append(line)
        with LOCK:
            print(f"{tag} {line}", flush=True)


def signature(size: int = 8192) -> None:
    """The same four bursts as workload.signature, on GPU 0."""
    import torch

    dev = torch.device("cuda:0")
    a = torch.randn(size, size, device=dev, dtype=torch.bfloat16)
    a @ a
    torch.cuda.synchronize(dev)
    for i, on in enumerate((0.5, 0.5, 0.5, 1.5)):
        log(f"burst {i} on")
        t = time.time()
        while time.time() - t < on:
            a @ a
            torch.cuda.synchronize(dev)
        log(f"burst {i} off")
        time.sleep(0.5 if i < 3 else 2.0)
    del a
    torch.cuda.empty_cache()


def parse_child(lines: list[str]) -> dict:
    out = {}
    for line in lines:
        t, _, msg = line.partition(" ")
        if msg == "measure start":
            out["measure"] = float(t)
        elif msg.startswith("measure end"):
            out["measure_end"] = float(t)
        elif msg.startswith("summary "):
            out["summary"] = json.loads(msg[len("summary "):])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gpu0", required=True, help="workload.py arguments for GPU 0, or 'idle'")
    p.add_argument("--gpu1", required=True, help="workload.py arguments for GPU 1, or 'idle'")
    p.add_argument("--seconds", type=float, default=60, help="measured region, both GPUs at once")
    p.add_argument("--idle-before", type=float, default=3)
    p.add_argument("--idle-after", type=float, default=3)
    p.add_argument("--ready-timeout", type=float, default=600, help="load + warm-up limit")
    p.add_argument("--signature-size", type=int, default=8192)
    a = p.parse_args()
    # ssh dropping (SIGHUP) or make gpu-stop (SIGTERM): still stop the workloads
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda n, f: sys.exit(f"signal {n}"))

    gpus = {0: describe(a.gpu0), 1: describe(a.gpu1)}
    states = [gpus[i]["state"] for i in (0, 1)]
    label = dict(
        combo=f"{SHORT[states[0]]}+{SHORT[states[1]]}",
        any_training="training" in states,
        n_training=states.count("training"),
        n_busy=sum(s != "idle" for s in states),
    )
    pair = dict(gpu0=gpus[0], gpu1=gpus[1], label=label, seconds=a.seconds)
    log(f"pair config {json.dumps(pair, sort_keys=True)}")
    for i in (0, 1):
        g = gpus[i]
        log(
            f"pair gpu{i} {g['state']}"
            + (f" model={g['model']} batch={g['batch']} seq={g['seq']}" if g["model"] else "")
        )
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        for line in q.strip().splitlines():
            log(f"gpus map {line.strip()}")
    except (OSError, subprocess.TimeoutExpired):
        pass
    gpu_snapshot("before")

    tmp = Path(tempfile.mkdtemp(prefix=f"pair_{os.getpid()}_"))
    go, stop = tmp / "go", tmp / "stop"
    children: dict[int, tuple[subprocess.Popen, threading.Thread, list]] = {}

    def kill_all() -> None:
        for proc, _, _ in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc, _, _ in children.values():
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()

    def failed() -> int | None:
        for i, (proc, _, _) in children.items():
            if proc.poll() not in (None, 0):
                return i
        return None

    rc = 0
    try:
        for i in (0, 1):
            if gpus[i]["state"] == "idle":
                continue
            cmd = [
                sys.executable, "-u", str(HERE / "workload.py"), *shlex.split(gpus[i]["args"]),
                "--gpu", str(i), "--no-signature", "--idle-before", "0", "--idle-after", "0",
                "--ready-file", str(tmp / f"ready{i}"), "--go-file", str(go), "--until-file", str(stop),
                "--max-seconds", str(max(900.0, a.ready_timeout + a.seconds + 120)),
            ]
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            sink: list[str] = []
            th = threading.Thread(target=relay, args=(f"g{i}", proc.stdout, sink), daemon=True)
            th.start()
            children[i] = (proc, th, sink)
            log(f"pair child gpu{i} pid={proc.pid} cmd={shlex.join(cmd[2:])}")

        log("phase load start")
        t = time.time()
        while not all((tmp / f"ready{i}").exists() for i in children):
            if (i := failed()) is not None:
                raise RuntimeError(f"gpu{i} workload exited {children[i][0].returncode} before it was ready")
            if time.time() - t > a.ready_timeout:
                raise RuntimeError(f"not ready after {a.ready_timeout:g} s")
            time.sleep(0.1)
        log("phase load end")

        signature(a.signature_size)
        log("phase idle start")
        time.sleep(a.idle_before)
        log("phase idle end")

        go.touch()
        t_go = time.time()
        log("pair go", t_go)
        snaps = [a.seconds * f for f in (0.1, 0.5, 0.9)]
        for at in snaps:
            while time.time() - t_go < at:
                if (i := failed()) is not None:
                    raise RuntimeError(f"gpu{i} workload exited {children[i][0].returncode} while measuring")
                time.sleep(0.05)
            gpu_snapshot("during")
        while time.time() - t_go < a.seconds:
            time.sleep(0.01)
        stop.touch()
        t_stop = time.time()
        log("pair stop", t_stop)

        for i, (proc, th, _) in children.items():
            proc.wait(timeout=a.seconds + 600)
            th.join(timeout=10)
        if (i := failed()) is not None:
            raise RuntimeError(f"gpu{i} workload exited {children[i][0].returncode}")

        info = {i: parse_child(sink) for i, (_, _, sink) in children.items()}
        starts = [v["measure"] for v in info.values() if "measure" in v]
        ends = [v["measure_end"] for v in info.values() if "measure_end" in v]
        if len(starts) != len(children) or len(ends) != len(children):
            raise RuntimeError("a workload logged no measured region")
        m0 = max(starts) if starts else t_go
        m1 = min(ends) if ends else t_stop
        log("measure start", m0)
        log("measure end steps=0", m1)

        log("phase idle start")
        time.sleep(a.idle_after)
        log("phase idle end")
        gpu_snapshot("after")

        first = info.get(0) or info.get(1) or {}
        fs = first.get("summary", {})
        summary = dict(
            pair=pair,
            # check_sweep / ood.py read these two keys; model and mode name the pair
            config=dict(
                model="pair:" + "|".join(gpus[i]["model"] or "idle" for i in (0, 1)),
                mode=label["combo"],
                gpu=0,
            ),
            cell=dict(
                batch=gpus[0]["batch"] or gpus[1]["batch"] or 0,
                seq=gpus[0]["seq"] or gpus[1]["seq"] or 0,
                new_tokens=0,
            ),
            measured_s=m1 - m0,
            env=fs.get("env"),
            gpus={f"gpu{i}": v.get("summary") for i, v in info.items()},
            argv=sys.argv[1:],
        )
        log(f"summary {json.dumps(summary, sort_keys=True)}")
    except Exception as e:  # noqa: BLE001 -- any failure: stop both GPUs, say why
        log(f"ERROR {e}")
        rc = 1
    finally:
        stop.touch()
        kill_all()
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    sys.exit(rc)


if __name__ == "__main__":
    main()
