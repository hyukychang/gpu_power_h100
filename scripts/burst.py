"""Sensor test for the H100 clamp: idle, then on/off bursts of GPU load.

Standalone: needs only PyTorch with CUDA, nothing else from this repository.

    python burst.py                                   # every GPU, full load, 3 x 10 s
    python burst.py --gpus 0 --size 4096 --load 0.3 --lead 5 --on 2 --off 2 --cycles 15

--load sets how hard each burst is: within every 100 ms slice of an "on" phase
the GPUs compute for load x 100 ms and sleep for the rest. Below 1.0 that
leaves room for anyone else sharing the card.

A light, regular rhythm is meant to be found by folding the trace on its
period (scripts/fold_trace.py); a full-load burst should be visible by eye.

The clamp reads the SUM of all cards it encircles. Each line starts with a
UNIX timestamp, so the bursts can be matched to the trace afterwards.
"""

import argparse
import time

import torch

SLICE_S = 0.1


def log(msg: str) -> None:
    print(f"{time.time():.6f} {msg}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="On/off GPU load for the clamp test.")
    p.add_argument("--gpus", default="all", help="'all' or a list such as 0 or 0,1")
    p.add_argument("--size", type=int, default=8192, help="bf16 matrix size N")
    p.add_argument("--load", type=float, default=1.0, help="busy fraction in a burst, 0-1")
    p.add_argument("--lead", type=float, default=20, help="idle seconds before the first burst")
    p.add_argument("--on", type=float, default=10, help="seconds per burst")
    p.add_argument("--off", type=float, default=10, help="idle seconds after each burst")
    p.add_argument("--cycles", type=int, default=3)
    a = p.parse_args()
    if not 0 < a.load <= 1:
        raise SystemExit("--load must be in (0, 1]")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    ids = range(torch.cuda.device_count()) if a.gpus == "all" else map(int, a.gpus.split(","))
    devs = [torch.device(f"cuda:{i}") for i in ids]
    names = ", ".join(f"{d.index}:{torch.cuda.get_device_name(d)}" for d in devs)
    log(
        f"gpus=[{names}] size={a.size} load={a.load} lead={a.lead} "
        f"on={a.on} off={a.off} cycles={a.cycles} period={a.on + a.off}"
    )

    mats = [torch.randn(a.size, a.size, device=d, dtype=torch.bfloat16) for d in devs]
    sync = lambda: [torch.cuda.synchronize(d) for d in devs]  # noqa: E731
    for m in mats:  # warm-up so cuBLAS setup does not land inside the first burst
        m @ m
    sync()

    time.sleep(a.lead)
    for i in range(a.cycles):
        log(f"burst {i} on")
        start = time.time()
        count = 0
        while time.time() - start < a.on:
            slice_end = time.time() + SLICE_S
            busy_end = time.time() + SLICE_S * a.load
            while time.time() < busy_end:
                for m in mats:
                    m @ m
                sync()  # sharp edges: the work ends when the clock says so
                count += 1
            time.sleep(max(0.0, slice_end - time.time()))
        elapsed = time.time() - start
        tflops = count * len(devs) * 2 * a.size**3 / elapsed / 1e12
        log(f"burst {i} off  {tflops:.1f} TFLOP/s average over the burst")
        time.sleep(a.off)
    log("done")


if __name__ == "__main__":
    main()
