"""Find a small periodic load in a capture by folding it on its known period.

Anything not locked to the period (other jobs, noise) averages out as the
cycles pile up; a load switched on and off with that period does not. As a
control the same trace is folded on a period it was NOT driven at: a real
signal shows up only on the true period.

    python scripts/fold_trace.py results/<session>/ --period 4    # trace.csv -> fold.png
    python scripts/fold_trace.py some/file.csv --period 4 --from 5 --to 65

--from/--to (seconds into the trace) keep only the stretch the bursts ran in.
Writes fold.png into the folder (or <csv>.fold.png) and prints the
peak-to-peak of each folded waveform.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BINS = 40


def fold(d: pd.DataFrame, period: float) -> pd.Series:
    phase_bin = ((d.time_s % period) / period * BINS).astype(int)
    return d.power_w.groupby(phase_bin).mean()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", type=Path, help="session folder, or a capture CSV")
    p.add_argument("--period", type=float, required=True, help="on + off, in seconds")
    p.add_argument("--from", dest="t0", type=float, default=None)
    p.add_argument("--to", dest="t1", type=float, default=None)
    a = p.parse_args()

    if a.csv.is_dir():
        csv, png, name = a.csv / "trace.csv", a.csv / "fold.png", a.csv.name
    else:
        csv, png, name = a.csv, a.csv.with_suffix(".fold.png"), a.csv.name
    d = pd.read_csv(csv, usecols=["time_s", "power_w"])
    if a.t0 is not None:
        d = d[d.time_s >= a.t0]
    if a.t1 is not None:
        d = d[d.time_s < a.t1]
    cycles = (d.time_s.max() - d.time_s.min()) / a.period
    control = a.period * 0.77  # not a multiple of the drive period

    fig, ax = plt.subplots(figsize=(8, 4))
    for period, label in ((a.period, "drive period"), (control, "control")):
        f = fold(d, period)
        p2p = f.max() - f.min()
        print(f"{label:12s} {period:6.3f} s  peak-to-peak {p2p:7.2f} W")
        ax.plot(f.index / BINS, f.values, label=f"{label} {period:.2f} s  p2p {p2p:.1f} W")
    ax.set_xlabel("phase (fraction of period)")
    ax.set_ylabel("mean power (W)")
    ax.set_title(f"{name}  folded over {cycles:.0f} cycles")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print(png)


if __name__ == "__main__":
    main()
