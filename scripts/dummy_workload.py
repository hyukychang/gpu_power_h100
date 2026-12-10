"""Stand-in for the real workload: run for N seconds, then exit.

Runs on the GPU host. It touches nothing and needs only the standard library, so
the system python3 runs it before any environment is set up. Every line starts
with a UNIX timestamp, the same clock the capture side logs with.

    python3 scripts/dummy_workload.py --seconds 60
    python3 scripts/dummy_workload.py --seconds 5 --exit-code 3    # test a failure
"""

import argparse
import socket
import sys
import time


def log(message: str) -> None:
    print(f"{time.time():.6f} {message}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stand-in workload: run for N seconds.")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument(
        "--exit-code", type=int, default=0, help="exit with this code, to test failure handling"
    )
    args = parser.parse_args()

    log(f"start host={socket.gethostname()} seconds={args.seconds}")
    for elapsed in range(1, args.seconds + 1):
        time.sleep(1)
        if elapsed % 10 == 0:
            log(f"running {elapsed}/{args.seconds} s")
    log(f"end exit={args.exit_code}")
    return args.exit_code


if __name__ == "__main__":
    sys.exit(main())
