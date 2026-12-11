"""Plot power_w over time_s from a capture CSV into a PNG next to it.

    python scripts/plot_trace.py results/idle_test.csv
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

csv = Path(sys.argv[1])
d = pd.read_csv(csv, usecols=["time_s", "power_w"])

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(d.time_s, d.power_w, linewidth=0.5)
ax.set_xlabel("time (s)")
ax.set_ylabel("power (W)")
ax.set_title(f"{csv.name}  mean {d.power_w.mean():.1f} W  std {d.power_w.std():.2f} W")
ax.grid(alpha=0.3)
fig.tight_layout()

png = csv.with_suffix(".png")
fig.savefig(png, dpi=120)
print(png)
