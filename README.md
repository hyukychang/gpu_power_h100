# gpu_power_h100

Measuring GPU workloads on an H100 NVL server through the power they draw, and
asking how much of the workload can be identified from that signal alone.

A Hall-effect current clamp sits on the 12 V conductors feeding the GPUs, and a
PicoScope samples its output. The question is whether that power trace is
enough to tell *which model* is running and whether it is *training or doing
inference*, with no access to the machine itself.

New here? Read **[`Previous.md`](Previous.md)** first, then
**[`EXPERIMENTS.md`](EXPERIMENTS.md)** for what gets captured on the H100. It covers what the RTX
3090 phase established and what the H100 is supposed to answer; most design
decisions here only make sense against it.

---

## The setup

```
   this machine (Mac)             capture host (Linux)            GPU host (H100 server)
 ┌──────────────────┐  ssh   ┌──────────────────────────┐  ssh  ┌───────────────────────┐
 │ make <target>    ├───────▶│ PicoScope 2408B           ├──────▶│ H100 NVL x2           │
 │ results/ (copy)  │        │ scripts/power_capture.py  │       │ runs the workload     │
 └──────────────────┘        │ results/ (originals)      │       └──────────┬────────────┘
                             └─────────────▲─────────────┘                  │ 12 V
                                           │ signal                ┌────────▼────────┐
                                           └───────────────────────┤ HSTS016L clamp  │
                                                                   └─────────────────┘
```

- **Mac** runs `make`. Every target is plain `ssh`, so the macOS system make
  (GNU Make 3.81) is enough. The Makefile is only ever read here, so editing it
  needs no push.
- **Capture host** has the PicoScope on USB and keeps the original results.
- **GPU host** runs the workload. It is **shared with other users' jobs**: a
  burst slows them down, and their load shows up in every trace.

The clamp encircles twelve +12 V conductors, three per 6-pin connector across
four VGAPWR connectors, so it reads the **sum** for every card those feed and
cannot separate one GPU from another. PCIe slot power is outside the clamp.

### What has been established about the sensor

| | |
|---|---|
| Works | 2026-12-14: five 3 s full-load bursts on both GPUs showed as five clear steps of about +150 W (`results/20261214T223302Z_sensor/`) |
| Clamp is reversed | more current reads as *lower* sensor voltage, hence `--current-direction -1` in `CAPTURE_ARGS` |
| Input window | 500 mV range with `--analog-offset-v -2.1` spans 1.6–2.6 V. At −2.5 V (2.0–3.0 V) it clipped at 2.0 V |
| Resolution | the 2408B is an **8-bit** scope: one real step is about 4.7 mV ≈ 9 W. Averaging (or sampling faster and averaging) is what buys finer resolution |
| Clocks | timestamps from the GPU host and the capture host line up with the trace by NTP alone, to well within a burst edge |

The sensor constants (2.5 V at 0 A, 6.25 mV/A) are the nominal ones; the zero
point of the reworked sensor has not been measured with the clamp off a cable.

---

## Setup

### ssh

Every host is an alias in `~/.ssh/config`; the Makefile names only aliases.

- **On the Mac:** an entry for the capture host and one for the GPU host.
- **On the capture host:** an entry for the GPU host too, because during
  `make run` the capture host connects to it on its own. Give that entry
  `ControlMaster auto`, `ControlPath ~/.ssh/cm-%C`, `ControlPersist 8h`, so one
  authenticated connection (`make auth`) is reused by every session, and
  register the capture host's key on the GPU host (`ssh-copy-id`).

If a host sits behind UT's Duo SSH gateway, its entry also needs the DuoConnect
`ProxyCommand` your admin gives you. DuoConnect logs in through a browser; on a
headless Linux box that browser has to reach you over X11 (`ForwardX11 yes`,
`XAuthLocation /opt/X11/bin/xauth` with XQuartz on the Mac). Snap Firefox does
not work over X11 forwarding; a non-snap browser such as `epiphany-browser`,
launched with `GDK_BACKEND=x11 GSK_RENDERER=cairo WEBKIT_DISABLE_DMABUF_RENDERER=1
WEBKIT_DISABLE_COMPOSITING_MODE=1`, does (pass it with DuoConnect's `-browser`).

### Python

One uv project, Python 3.11 (`.python-version`), one `.venv` per machine.

```bash
make pull      # git pull --ff-only on both hosts
make sync      # uv sync --locked on both hosts (GPU host adds GPU_EXTRAS)
```

- uv lives at `~/.local/bin/uv` on the hosts and is called by that full path:
  a command sent over ssh never reaches the line in `~/.bashrc` that puts it on
  `PATH`.
- `make sync` uses `--locked`, so the hosts never rewrite `uv.lock`. Lock on the
  Mac (`uv lock`), push, pull.
- `uv sync` **removes every extra it was not asked for**. The GPU host's extras
  therefore always come from `GPU_EXTRAS` (`--extra gpu` once torch is needed).
- Sessions run `uv run --no-sync`: a measurement never changes the environment.
- `picosdk` (base dependency) is only PicoTech's Python wrapper. The PicoSDK
  shared libraries (`libps2000a`) must be installed system-wide on the capture
  host; `scripts/check_scope.py` tells you whether they load.

---

## Using it

All settings live in **`defaults.mk`**: host aliases, repo paths, uv, every
scope and sensor value, the default workload, capture window and burst rhythm.
The Makefile itself has nothing to edit.

- `defaults.mk` is tracked: the team's defaults. Change it only for something
  true for everyone (a new calibration, say).
- `config.mk` is yours and gitignored, and optional: put only the lines you
  change in it (your own ssh aliases, say). A template is at the top of
  `defaults.mk`.
- The command line wins over both, for one run: `make sensor-test SAMPLE_HZ=10000`.

`power_capture.py` has no defaults of its own: every scope and sensor value is
required, and the Makefile passes all of them from the settings. The RTX phase
captured everything at 1000 Hz, 500MV, -2.5 V offset, 12 V (669 of 669
metadata files); the H100 differs only in the offset (-2.1 V) and direction (-1).

| Target | What it does |
|---|---|
| `make` | hostname and pwd on both hosts |
| `make gpu CMD='…'` / `make capture CMD='…'` | run one command on one host, from its repo dir |
| `make pull` / `make sync` / `make check` | keep hosts in step; `check` shows git HEAD, uv, and the capture host's GPU connection |
| `make work_capture CMD='uv run --no-sync python scripts/x.py --args'` | **run any script on the GPU host while the capture host records** |
| `make sensor-test` | the clamp test: `burst.py` on/off rhythm, plotted and folded |
| `make download-list` / `make download MODELS=…` / `make download-check` | model sizes vs disk / fetch them into `HF_HOME` on the GPU host (detached) / which are complete (offline) |
| `make preflight PREFLIGHT_ARGS='…'` | OOM boundary per model, mode and sequence on the GPU host, always under `PREFLIGHT_MEM_GIB` (detached, resumable); `preflight-report`, `preflight-fetch`, `gpu-tail` |
| `make gpu-stop` | stop this account's download, preflight, workload or burst on the GPU host |
| `make sweep MANIFEST='manifests/…'` | **unattended**: the capture host runs every cell of the manifests itself, so this machine can sleep; `sweep-status`, `sweep-stop`, `sweep-fetch` |
| `make auth` | open the capture host's ssh connection to the GPU host |
| `make run` (`start` + `wait`), `make status` | a session driven by the capture host, independent of the Mac |

### `make work_capture`

```bash
make work_capture CMD='uv run --no-sync python scripts/burst.py --gpus 0 --cycles 3' CAPTURE_S=90
```

1. The capture host starts recording `CAPTURE_S` seconds in the background.
2. Five seconds later the GPU host runs `CMD` from its repo dir. Its output,
   bracketed by `<unix> workload start` and `<unix> workload end exit=N`, is
   saved as `workload.log`.
3. When the capture is written, `plot.png` is drawn with the workload start and
   end (and any `burst N on/off` lines) marked, and the folder is copied here.

The capture is a **fixed window** (the scope runs in block mode), so
`CAPTURE_S` must cover start-up plus the whole run; `plot_trace.py` prints a
warning when it did not. A failing `CMD` still leaves the capture saved.

### `make sensor-test`

Same flow with `scripts/burst.py` and `BURST_ARGS`, plus `fold_trace.py`, which
averages the trace over the burst period: a load locked to that period survives
the averaging, everything else (noise, other users' jobs) cancels. A real signal
has a far larger peak-to-peak on the drive period than on the control period.
`BURST_PERIOD` must equal `--on + --off`.

### Quoting

`CMD` travels inside `"…"` to ssh, so it may not contain `"` or `$`.
`WORKLOAD` and `GPU_DIR` travel inside `'…'` within that, so not `'` either.
For anything more involved, put it in a script and run the script.

---

## Results

`results/` is gitignored (traces are large and not regenerable); share it
separately. One folder per session, identical on the capture host and the Mac:

```
results/<UTC session id>_<kind>/      kind: sensor, work, run, idle
├─ config.txt        the settings this run used
├─ trace.csv         adc_count plus derived sensor_voltage_v, current_a, power_w
├─ trace.meta.json   scope settings and capture_started_utc
├─ capture.log       power_capture.py output
├─ workload.log      GPU-host output, every line led by a UNIX timestamp
├─ plot.png          trace, with workload/burst intervals when workload.log exists
└─ fold.png          sensor-test only
```

`workload.log` is what labels the trace. Without it a capture is just a power
curve.

---

## Layout

```
gpu_power_h100/
├─ Makefile          everything is driven from here
├─ defaults.mk       every setting, the team's defaults (tracked)
├─ config.mk         your overrides (gitignored, optional)
├─ README.md         this file
├─ Previous.md       the RTX findings and the H100 plan
├─ EXPERIMENTS.md    the H100 blocks, OOD splits, and how to run a cell
├─ pyproject.toml    base deps everywhere, `gpu` extra for the GPU host
├─ uv.lock
├─ scripts/          every script, flat; see scripts/README.md
├─ manifests/        cell lists for make sweep, one GPU-host command per line
└─ results/          gitignored, one folder per session
```

## Next

1. A streaming `capture.py` that stops on a STOP file, so the window no longer
   has to be sized in advance (see `scripts/README.md`).
2. The sampling-rate block from `Previous.md` (1/5/10 kHz), which the 8-bit
   resolution makes more important.
3. `align.py`: a match score between the burst pattern and the trace, so a
   mislabelled trace fails loudly.
