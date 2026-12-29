"""Check that every cell of a sweep (or any work folders) was recorded properly.

    python3 scripts/check_sweep.py results/20261228T072300Z_sweep
    python3 scripts/check_sweep.py results/2026122*_work
    python3 scripts/check_sweep.py results/..._sweep --csv cells.csv

Standard library only, so it runs on the Mac without the project's .venv.

Per cell:
    files      config.txt trace.csv trace.meta.json workload.log capture.log plot.png
    scope      sample count = window x rate, no input overflow, ADC not clipped
    workload   exit 0, measure start/end and a summary present
    align      the four signature bursts found in the trace by correlation; the
               shift is GPU-host clock -> capture-host clock (should be the same
               small value in every cell), the contrast is burst-on minus
               burst-off power (signature visible at all)
    coverage   the whole workload, load to final idle, inside the capture window
    power      idle before measuring, the measured region (mean, std), and the
               rise over idle
    steps      count, median ms, max/median (a stall shows up as a large ratio),
               ms per generated token for decoder inference
    quiet      the other GPU idle and no foreign compute process before and after

Any failed check is listed under the cell and counted at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

FILES = ("config.txt", "trace.csv", "trace.meta.json", "workload.log", "capture.log", "plot.png")
BIN_S = 0.01  # alignment resolution
MAX_SHIFT_S = 3.0


def work_dirs(args: list[str]) -> list[Path]:
    out = []
    for a in args:
        p = Path(a)
        if p.name.endswith("_sweep") and (p / "sweep.log").exists():
            for line in (p / "sweep.log").read_text().splitlines():
                m = re.search(r" cell \d+/\d+ (\S+) ", line)
                if m:
                    out.append(p.parent / f"{m.group(1)}_work")
        elif p.is_dir():
            out.append(p)
    return out


def parse_workload(path: Path) -> dict:
    w = dict(bursts=[], gpus={"before": [], "after": []}, apps={"before": [], "after": []})
    on = None
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split(" ", 1)
        try:
            t = float(parts[0])
        except ValueError:
            continue
        msg = parts[1] if len(parts) > 1 else ""
        if msg.startswith("workload start"):
            w["start"] = t
        elif msg.startswith("workload end"):
            w["end"], w["exit"] = t, msg.split("exit=")[-1].strip()
        elif msg == "phase load start":
            w["load"] = t
        elif re.match(r"burst \d+ on", msg):
            on = t
        elif re.match(r"burst \d+ off", msg) and on is not None:
            w["bursts"].append((on, t))
            on = None
        elif msg == "phase idle start" and "measure" not in w:
            w["idle0"] = t
        elif msg == "phase idle end" and "measure" not in w:
            w["idle1"] = t
        elif msg == "measure start":
            w["measure"] = t
        elif msg.startswith("measure end"):
            w["measure_end"] = t
        elif msg.startswith("summary "):
            w["summary"] = json.loads(msg[len("summary "):])
        elif msg.startswith("gpus "):
            tag, rest = msg[5:].split(" ", 1)
            f = [x.strip() for x in rest.split(",")]
            if tag in w["gpus"]:
                (w["apps"] if f[0].startswith("GPU-") else w["gpus"])[tag].append(f)
    return w


def read_trace(path: Path) -> tuple[list[float], list[float], int, int]:
    """Unix times, power, and the ADC extremes."""
    ts, pw, lo, hi = [], [], 1 << 30, -(1 << 30)
    with path.open() as fh:
        for r in csv.DictReader(fh):
            ts.append(float(r["unix_time_s_estimated"]))
            pw.append(float(r["power_w"]))
            a = int(r["adc_count"])
            lo, hi = min(lo, a), max(hi, a)
    return ts, pw, lo, hi


def binned(ts: list[float], pw: list[float]) -> tuple[float, list[float]]:
    t0 = ts[0]
    n = int((ts[-1] - t0) / BIN_S) + 1
    acc, cnt = [0.0] * n, [0] * n
    for t, p in zip(ts, pw):
        k = int((t - t0) / BIN_S)
        acc[k] += p
        cnt[k] += 1
    last = acc[0] / max(cnt[0], 1)
    out = []
    for a, c in zip(acc, cnt):
        last = a / c if c else last
        out.append(last)
    return t0, out


def mean_between(t0: float, b: list[float], a: float, z: float) -> float | None:
    i, j = max(0, int((a - t0) / BIN_S)), min(len(b), int((z - t0) / BIN_S))
    return st.fmean(b[i:j]) if j > i else None


def align(t0: float, b: list[float], bursts: list[tuple[float, float]]):
    """Shift (s) that best lines the logged bursts up with the trace, and the contrast."""
    lo, hi = bursts[0][0] - 1.0, bursts[-1][1] + 1.5
    grid = [lo + k * BIN_S for k in range(int((hi - lo) / BIN_S))]
    tpl = [1.0 if any(a <= g < z for a, z in bursts) else 0.0 for g in grid]
    tm = st.fmean(tpl)
    tc = [x - tm for x in tpl]
    best = (-2.0, 0.0)
    steps = int(MAX_SHIFT_S / BIN_S)
    for s in range(-steps, steps + 1):
        off = int((lo - t0) / BIN_S) + s
        if off < 0 or off + len(grid) > len(b):
            continue
        seg = b[off : off + len(grid)]
        sm = st.fmean(seg)
        num = sum(c * (x - sm) for c, x in zip(tc, seg))
        den = (sum(c * c for c in tc) * sum((x - sm) ** 2 for x in seg)) ** 0.5
        r = num / den if den else 0.0
        if r > best[0]:
            best = (r, s * BIN_S)
    r, shift = best
    on = [mean_between(t0, b, a + shift + 0.1, z + shift - 0.05) for a, z in bursts]
    off = [
        mean_between(t0, b, z + shift + 0.15, a2 + shift - 0.05)
        for (_, z), (a2, _) in zip(bursts, bursts[1:])
    ]
    on, off = [x for x in on if x is not None], [x for x in off if x is not None]
    contrast = st.fmean(on) - st.fmean(off) if on and off else None
    return shift, r, contrast


def check(d: Path) -> dict:
    c = dict(dir=d.name, problems=[])
    bad = c["problems"].append
    missing = [f for f in FILES if not (d / f).exists()]
    if missing:
        bad("missing " + " ".join(missing))
    cfg = {}
    if (d / "config.txt").exists():
        for line in (d / "config.txt").read_text().splitlines():
            k, _, v = line.partition(" ")
            cfg[k] = v.strip()
    c["cmd"] = cfg.get("cmd", "")
    if not (d / "trace.csv").exists() or not (d / "workload.log").exists():
        return c

    meta = json.loads((d / "trace.meta.json").read_text())
    want = round(meta["capture_window_seconds"] * meta["actual_sampling_frequency_hz"])
    if meta["sample_count"] != want:
        bad(f"samples {meta['sample_count']} != {want}")
    if meta.get("input_overflow"):
        bad("scope input overflow")

    w = parse_workload(d / "workload.log")
    s = w.get("summary", {})
    cell, conf = s.get("cell", {}), s.get("config", {})
    c.update(
        model=conf.get("model", "?"),
        mode=conf.get("mode", "?"),
        batch=cell.get("batch"),
        seq=cell.get("seq"),
        new=cell.get("new_tokens") or 0,
    )
    if w.get("exit") != "0":
        bad(f"workload exit={w.get('exit')}")
    for k in ("measure", "measure_end", "summary"):
        if k not in w:
            bad(f"no {k} in workload.log")

    ts, pw, lo, hi = read_trace(d / "trace.csv")
    full = meta.get("maximum_adc_count", 32512)
    if hi >= full or lo <= -full:
        bad(f"ADC clipped ({lo}..{hi} of +-{full})")
    t0, b = binned(ts, pw)

    shift = 0.0
    if len(w["bursts"]) == 4:
        shift, r, contrast = align(t0, b, w["bursts"])
        c.update(shift_s=shift, corr=r, burst_w=contrast)
        if r < 0.6:
            bad(f"signature not found (corr {r:.2f})")
        if contrast is not None and contrast < 30:
            bad(f"signature weak ({contrast:.0f} W)")
    else:
        bad(f"{len(w['bursts'])} bursts logged, expected 4")

    t_end = ts[-1]
    first = w.get("load", w.get("start"))
    if first is not None and first + shift < ts[0]:
        bad(f"workload began {ts[0] - first - shift:.1f} s before the capture")
    if "end" in w and w["end"] + shift > t_end:
        bad(f"workload ended {w['end'] + shift - t_end:.1f} s after the capture")

    if "idle0" in w and "idle1" in w:
        c["idle_w"] = mean_between(t0, b, w["idle0"] + shift + 0.5, w["idle1"] + shift)
    if "measure" in w and "measure_end" in w:
        i = int((w["measure"] + shift - t0) / BIN_S)
        j = int((w["measure_end"] + shift - t0) / BIN_S)
        seg = b[max(i, 0) : min(j, len(b))]
        if seg:
            c["meas_w"], c["meas_sd"] = st.fmean(seg), st.pstdev(seg)
    if c.get("idle_w") and c.get("meas_w"):
        c["rise_w"] = c["meas_w"] - c["idle_w"]

    c["steps"] = s.get("steps")
    med, mx = s.get("step_ms_median"), s.get("step_ms_max")
    c["step_ms"] = med
    if med and mx:
        c["max_med"] = mx / med
        if mx / med > 3:
            bad(f"step stall: max {mx:.0f} ms vs median {med:.0f} ms")
    if c["mode"] == "inference" and c["new"] and med:
        c["ms_tok"] = med / c["new"]
    if c["steps"] is not None and c["steps"] < 5:
        bad(f"only {c['steps']} measured steps")

    gpu = conf.get("gpu", 0)
    for tag in ("before", "after"):
        for f in w["gpus"][tag]:
            if f[0].isdigit() and int(f[0]) != gpu:
                mem, util = float(f[2]), float(f[4])
                if mem > 1000 or util > 5:
                    bad(f"GPU {f[0]} busy {tag} ({mem:.0f} MiB, {util:.0f} %)")
        if len(w["apps"][tag]) > 1:
            bad(f"{len(w['apps'][tag])} compute processes {tag}")
    c["start"] = datetime.utcfromtimestamp(ts[0]).strftime("%H:%M")
    return c


def fmt(x, spec: str) -> str:
    return format(x, spec) if isinstance(x, (int, float)) else "-".rjust(len(format(0, spec)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="+", help="a *_sweep folder or *_work folders")
    p.add_argument("--csv", help="also write one row per cell here")
    a = p.parse_args()

    dirs = work_dirs(a.paths)
    if not dirs:
        sys.exit("no work folders found")
    rows = []
    print(
        f"{'cell':16s} {'model':13s} {'mode':5s} {'b':>3s} {'seq':>4s} {'new':>3s} "
        f"{'shift':>6s} {'corr':>4s} {'burst':>5s} {'idle':>5s} {'meas':>5s} {'sd':>4s} "
        f"{'rise':>5s} {'steps':>5s} {'ms':>7s} {'mx/md':>5s} {'ms/tk':>5s}"
    )
    for d in dirs:
        c = check(d)
        rows.append(c)
        print(
            f"{c['dir'][:16]:16s} {c.get('model', '?')[:13]:13s} {c.get('mode', '?')[:5]:5s} "
            f"{fmt(c.get('batch'), '3d')} {fmt(c.get('seq'), '4d')} {fmt(c.get('new'), '3d')} "
            f"{fmt(c.get('shift_s'), '6.2f')} {fmt(c.get('corr'), '4.2f')} {fmt(c.get('burst_w'), '5.0f')} "
            f"{fmt(c.get('idle_w'), '5.0f')} {fmt(c.get('meas_w'), '5.0f')} {fmt(c.get('meas_sd'), '4.0f')} "
            f"{fmt(c.get('rise_w'), '5.0f')} {fmt(c.get('steps'), '5d')} {fmt(c.get('step_ms'), '7.1f')} "
            f"{fmt(c.get('max_med'), '5.2f')} {fmt(c.get('ms_tok'), '5.1f')}"
        )
        for prob in c["problems"]:
            print(f"    !! {prob}")

    bad = [c for c in rows if c["problems"]]
    shifts = [c["shift_s"] for c in rows if "shift_s" in c]
    print(f"\n{len(rows)} cells, {len(rows) - len(bad)} clean, {len(bad)} with problems")
    if shifts:
        print(
            f"clock shift GPU->capture host: median {st.median(shifts):+.2f} s, "
            f"range {min(shifts):+.2f} .. {max(shifts):+.2f} s"
        )
    idles = [c["idle_w"] for c in rows if c.get("idle_w")]
    if idles:
        print(f"idle power: median {st.median(idles):.0f} W, range {min(idles):.0f} .. {max(idles):.0f} W")
    if a.csv:
        keys = [k for k in rows[0] if k != "problems"] + ["problems"]
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
            wr.writeheader()
            for r in rows:
                wr.writerow({**r, "problems": "; ".join(r["problems"])})
        del keys
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
