# gpu_power_h100

Measuring GPU workloads on an H100 NVL through the power they draw, and asking
how much of the workload can be identified from that signal alone.

A current clamp sits on the 12 V conductors feeding the GPUs. A PicoScope
samples the clamp's output. The question is whether the resulting power trace is
enough to tell *which model* is running and whether it is *training or doing
inference* — with no access to the machine itself.

New here? Read **[`Previous.md`](Previous.md)**. It covers what the RTX 3090
phase established and what the H100 is supposed to answer; most of the design
decisions in this repository only make sense against it.

---

## The physical setup

```
       ASUS ESC4000A-E12 chassis                       separate Linux desktop
    ┌────────────────────────────────┐                ┌──────────────────────┐
    │  H100 NVL ×N                   │                │                      │
    │     ▲                          │                │   PicoScope 2408B    │
    │     │ 12 V power               │                │          │           │
    │  ┌──┴──────────────┐           │   signal line  │          ▼           │
    │  │ Hall clamp      ├───────────┼────────────────┼──▶  power_trace.csv   │
    │  │ HSTS016L-100A   │           │                │                      │
    │  └─────────────────┘           │                └──────────────────────┘
    │     ▲                          │
    │  VGAPWR 1-8 on the motherboard │                    CAPTURE host
    └────────────────────────────────┘                     (ut-linux)
              GPU host
          (H100; ut-rtx for now)
```

The clamp encircles **twelve +12 V conductors** — three per connector across
four VGAPWR connectors. A 6-pin PCIe connector carries +12 V on pins 1–3 and
ground on pins 4–6, so taking only the first three per connector keeps the
return current outside the clamp, where it cannot cancel. The clamp therefore
reads the **sum** of the current going to every card those four connectors feed.
It cannot separate one GPU from another.

Sensor: 2.5 V at zero current, 6.25 mV/A. At the 500 mV scope range one ADC
count is 15.4 µV — 2.5 mA, or about 0.03 W.

---

## Why two machines, and what it costs

On the RTX rig the workload and the capture were one process on one box, so
every trace arrived with its phase boundaries already attached. Here they are
separate machines sharing no process. Two things replace that:

1. **UNIX timestamps on both sides.** NTP puts the clocks within a few
   milliseconds, enough to find the right region of a trace.
2. **A signature burst pattern.** Before the real work the GPU host runs a fixed
   pattern — three short bursts and one long one, like a clapperboard. It is
   unmistakable in the trace, and matching it gives an offset without trusting
   the clocks at all. The asymmetry fixes the direction, so the matcher cannot
   lock onto a periodic workload by mistake.

```
  armed
    │
    ├─ lead-in ─┤── signature ──┤──────── main workload ────────┤─ tail ─┤
    │           │                │                              │        │
    │           │  ▁▀▁▀▁▀▁▀▀▀▀▁  │                              │        │
    │           │  ■ ■ ■  ███    │                              │        │
    │           │ 0.25×3   1.0s  │                              │        │
    └──────────────────────── one capture ──────────────────────────────┘
```

The long burst marks "main starts next".

---

## Layout

```
gpu_power_h100/
├─ Makefile              orchestration: sends commands to both hosts over SSH
├─ README.md             this file
├─ Previous.md           the RTX findings and the H100 plan
├─ config.env.example    copy to config.env and set your hosts
├─ pyproject.toml        base deps everywhere, `gpu` extra for the GPU host
├─ scripts/              every script, flat. See scripts/README.md
│  ├─ check_scope.py        capture host — is the PicoScope there?
│  └─ picosdk_runtime.py    capture host — PicoSDK library path helper
└─ results/<session>/    one directory per session, collected from both hosts
```

Everything is keyed on a **session id**, a UTC timestamp both machines share, so
their outputs land in matching directories and can be joined afterwards.

`results/` is gitignored. Power traces are large and not regenerable, so they
belong in a data archive rather than in git.

---

## Environment

One uv project, one `.venv` per machine, Python 3.11 (pinned in
`.python-version`).

```bash
uv sync                  # capture host, or a laptop: everything but torch
uv sync --extra gpu      # GPU host: adds torch, transformers, accelerate
```

The base dependencies cover capture, alignment and plotting — numpy, pandas,
scipy, scikit-learn, matplotlib and `picosdk` — about 140 MB in total, so none
of it is opt-in. Only `gpu` is an extra, because torch alone is 379 MB on macOS
and several gigabytes as a cu128 wheel on Linux, and the capture host never
needs it.

### picosdk: wrapper versus shared libraries

`picosdk` in `uv sync` is PicoTech's **pure-Python wrapper**, pulled from their
git repository. It installs on any machine. What it does *not* bring is the
PicoSDK **native shared libraries**, which the wrapper loads through `ctypes`
at the moment a driver module is imported.

So on a machine without them, `import picosdk` succeeds and
`from picosdk.ps2000a import ps2000a` raises `CannotFindPicoSDKError`. If
`scripts/check_scope.py` reports that the driver could not be found, the fix is
a system package, not a Python one. Those libraries only need to exist on the
capture host.

### One caution about `uv sync`

**`uv sync` reconciles the environment to exactly the extras you name and
removes everything else.** On the old rig it silently removed `tensorflow` and
later `transformers`, and both failures surfaced much later as unrelated import
errors. To *add* one package to a working environment use `uv pip install
<pkg>`, which is additive. Reserve `uv sync` for setting a machine up from
scratch.

## Getting started

```bash
cp config.env.example config.env
$EDITOR config.env           # set your hosts

make help                    # target list
make doctor                  # print the resolved config, run nothing
make test-remote             # write a file on each host — proves SSH and paths
make session                 # the full flow
```

`make` must be **GNU Make 4.0+**; the handshake loops use `.ONESHELL`, added in
3.82. Both Linux hosts have 4.x. macOS still ships 3.81, so either drive the
session from one of the hosts, or `brew install make` and use `gmake`.

### What `make session` does

```
dirs           create results/<session>/ on both machines
capture-start  start the capture, then block until it reports ARMED
workload       signature pattern, then the main workload
capture-stop   touch STOP, then block until the trace is written
collect        copy both halves into ./results/<session>/
align          join the trace with the workload log
```

Two handshakes carry the correctness of the whole thing:

- **ARMED** — the capture must be recording before the first signature burst.
  Otherwise the sync marker is clipped and the session cannot be aligned. The
  capture touches `ARMED` only once it is actually recording, so this is a
  handshake and not a `sleep`.
- **STOP** — the capture must outlast the workload so the trace brackets
  everything. An `EXIT` trap stops the capture even if the workload crashes;
  otherwise a scope process is left holding the device.

---

## Driving it by hand

This is the part worth knowing. Every step is one SSH command, and you control
what that command is.

```bash
# anything, on either host, from its repo root
make sh HOST=gpu     CMD='nvidia-smi'
make sh HOST=capture CMD='ls -la results'
make gpu-sh     CMD='python -c "import torch; print(torch.cuda.device_count())"'
make capture-sh CMD='uv run python scripts/check_scope.py'

# one pipeline step at a time
make capture-start
make workload
make capture-stop

# replace what a step runs, without touching the Makefile
make workload CMD_WORKLOAD='python scripts/my_experiment.py --foo'
```

The `CMD_*` block near the top of the Makefile holds one variable per step.
Targets do nothing but send those over SSH, so changing what a machine runs is a
one-line edit — in the Makefile, in `config.env`, or on the command line.

One constraint: each value is wrapped in double quotes for `ssh`, so it may
contain **at most one layer of single quotes and no `$`**. Anything else is
expanded or re-quoted by the local shell before `ssh` sees it. Point the value
at a script and neither matters.

### Running a side locally

Leave `GPU_SSH` or `CAPTURE_SSH` empty and that side runs on the machine you
invoke from; the recipes switch to `bash -c`, which takes the same single-string
argument `ssh` does.

```bash
make session CAPTURE_SSH=                      # capture side local
make session SESSION=20261210T120000Z          # reuse an id
make session GPU_SSH='ssh h100'                # once the H100 is reachable
```

---

## Current state

The Makefile is complete and tested end to end. Most of the scripts it calls are
not written yet, so those `CMD_*` variables hold placeholders built from
`mkdir`, `echo` and `date`. That is deliberate: it exercises SSH, the paths,
both handshakes and the collect step against any Linux box, before the H100 and
the scope are reachable.

| Step | Now | Will be |
|---|---|---|
| `CMD_SCOPE_CHECK` | `scripts/check_scope.py` | — already real |
| `CMD_GPU_CHECK` | `nvidia-smi --query-gpu=...` | — already real |
| `CMD_CAPTURE_START` | touch `ARMED`, wait for `STOP`, write a stub CSV | `scripts/capture.py` |
| `CMD_SIGNATURE` | append to `placeholder_events.log` | `scripts/signature.py` |
| `CMD_WORKLOAD` | append to `placeholder_events.log` | `scripts/workload.py` |
| `CMD_ALIGN` | `echo` | `scripts/align.py` |

### Why the H100 is not in the loop yet

The clamp is installed and the scope reads it, so the sensor is powered and the
signal path works. But with the server on and idle the trace sits at the
zero-current level, and on the RTX an idle GPU produced about 48 mV of offset —
roughly 7.7 A. Either the split core did not close around the twelve-wire
bundle, or the reworked sensor's zero point shifted.

Telling those apart needs the current to **change**, which needs the ability to
run something on the server. Until then, `ut-rtx` stands in for the GPU host so
the orchestration can be finished and tested.

Once access arrives, `scripts/signature.py` plus `make workload` is the test:
if the bursts do not appear in the trace, the clamp is not reading the current.

### Planned order

1. **this change** — orchestration, docs, `check_scope.py`
2. `scripts/capture.py`, with the scope and sensor parameters that belong to it
3. `scripts/signature.py` and `scripts/workload.py` — unblocks sensor validation
4. `scripts/align.py` — must report a match score, because failing loudly beats
   labelling a trace wrongly
