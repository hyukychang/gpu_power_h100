"""Sensor test for the H100 clamp: idle, then three long bursts of full load.

Standalone: needs only PyTorch with CUDA, nothing else from this repository.

    python burst.py                 # every visible GPU
    CUDA_VISIBLE_DEVICES=0 python burst.py

Timeline (about 80 s):

    0-20 s   idle              warm-up matmul only, so allocation is not in a burst
    20-30 s  burst 0  full load on every GPU
    30-40 s  idle
    40-50 s  burst 1
    50-60 s  idle
    60-70 s  burst 2
    70-80 s  idle, then exit

The clamp reads the SUM of all cards it encircles, so every GPU is loaded at
once. Each line starts with a UNIX timestamp, so the bursts can be matched to
the trace afterwards. The TFLOP/s printed per burst proves the load happened.
"""

import time

import torch

IDLE_LEAD_S = 20
BURST_S = 10
GAP_S = 10
BURSTS = 3
N = 8192  # bf16 8192x8192 matmul: about 1.1 TFLOP each


def log(msg: str) -> None:
    print(f"{time.time():.6f} {msg}", flush=True)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    names = ", ".join(torch.cuda.get_device_name(d) for d in devs)
    log(f"gpus={len(devs)} [{names}]")

    mats = [torch.randn(N, N, device=d, dtype=torch.bfloat16) for d in devs]
    for m in mats:  # warm-up so cuBLAS setup does not land inside burst 0
        m @ m
    for d in devs:
        torch.cuda.synchronize(d)

    log(f"idle {IDLE_LEAD_S} s")
    time.sleep(IDLE_LEAD_S)

    for i in range(BURSTS):
        log(f"burst {i} on")
        start = time.time()
        count = 0
        while time.time() - start < BURST_S:
            for m in mats:
                m @ m
            for d in devs:
                torch.cuda.synchronize(d)  # sharp edges: the burst ends when the work does
            count += 1
        elapsed = time.time() - start
        tflops = count * len(devs) * 2 * N**3 / elapsed / 1e12
        log(f"burst {i} off  {tflops:.0f} TFLOP/s total")
        time.sleep(GAP_S)

    log("done")


if __name__ == "__main__":
    main()
