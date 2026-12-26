"""Plot power_w over time_s from a capture into a PNG.

    python scripts/plot_trace.py results/<session>/       # trace.csv -> plot.png
    python scripts/plot_trace.py some/file.csv            # file.csv  -> file.png

Given a session folder that also holds trace.meta.json and workload.log, the
workload's own UNIX timestamps are drawn onto the trace:

    <unix> workload start ...  /  <unix> workload end ...   (make work_capture)
    <unix> burst N on          /  <unix> burst N off ...    (burst.py, workload.py signature)
    <unix> measure start       /  <unix> measure end ...    (workload.py measured region)

and a warning is printed if the capture did not cover the whole workload,
which is what a too-short CAPTURE_S looks like.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def read_marks(folder: Path) -> dict | None:
    """Workload and burst intervals in trace seconds, and the capture length."""
    meta, log = folder / "trace.meta.json", folder / "workload.log"
    if not (meta.exists() and log.exists()):
        return None
    m = json.loads(meta.read_text())
    t0 = datetime.fromisoformat(m["capture_started_utc"]).timestamp()
    marks = {
        "window": m["capture_window_seconds"],
        "workload": [None, None],
        "bursts": [],
        "measure": [None, None],
    }
    burst_on = {}
    for line in log.read_text().splitlines():
        parts = line.split()
        try:
            t = float(parts[0]) - t0
        except (ValueError, IndexError):
            continue  # not a timestamped line
        if parts[1:3] == ["workload", "start"]:
            marks["workload"][0] = t
        elif parts[1:3] == ["workload", "end"]:
            marks["workload"][1] = t
        elif parts[1:3] == ["measure", "start"]:
            marks["measure"][0] = t
        elif parts[1:3] == ["measure", "end"]:
            marks["measure"][1] = t
        elif len(parts) >= 4 and parts[1] == "burst" and parts[3] == "on":
            burst_on[parts[2]] = t
        elif (
            len(parts) >= 4
            and parts[1] == "burst"
            and parts[3] == "off"
            and parts[2] in burst_on
        ):
            marks["bursts"].append((burst_on.pop(parts[2]), t))
    return marks


def main() -> None:
    arg = Path(sys.argv[1])
    if arg.is_dir():
        csv, png, name = arg / "trace.csv", arg / "plot.png", arg.name
    else:
        csv, png, name = arg, arg.with_suffix(".png"), arg.name
    d = pd.read_csv(csv, usecols=["time_s", "power_w"])

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(d.time_s, d.power_w, linewidth=0.5)

    marks = read_marks(arg) if arg.is_dir() else None
    if marks:
        for i, (a, b) in enumerate(marks["bursts"]):
            ax.axvspan(a, b, color="C1", alpha=0.2, label="burst" if i == 0 else None)
        m0, m1 = marks["measure"]
        if m0 is not None and m1 is not None:
            ax.axvspan(m0, m1, color="C2", alpha=0.12, label="measured")
        start, end = marks["workload"]
        if start is not None:
            ax.axvline(start, color="C2", lw=1.5, label="workload start")
            if start < 0:
                print(
                    f"WARNING: workload started {-start:.1f} s before the capture did"
                )
        if end is not None:
            ax.axvline(end, color="C3", lw=1.5, label="workload end")
            if end > marks["window"]:
                over = end - marks["window"]
                print(
                    f"WARNING: workload ended {over:.1f} s after the capture -- raise CAPTURE_S"
                )
        if marks["bursts"] or start is not None or end is not None or m0 is not None:
            ax.legend(loc="upper right")

    ax.set_xlabel("time (s)")
    ax.set_ylabel("power (W)")
    ax.set_title(f"{name}  mean {d.power_w.mean():.1f} W  std {d.power_w.std():.2f} W")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print(png)


if __name__ == "__main__":
    main()
