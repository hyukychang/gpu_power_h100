# scripts/

Every script, flat, with the machine it belongs to in the table below. The
Makefile decides which one runs where and passes every host, path and setting,
so nothing in this directory assumes a particular host. A script that runs on a
host must be pushed and pulled (`make pull`) before a change takes effect.

| Script | Runs on | Status |
|---|---|---|
| `power_capture.py` | capture | **present** — fixed-window block capture to `trace.csv` + `trace.meta.json`. Copied from the RTX repository. Every scope and sensor argument is required (the old defaults were 100 kHz and 5 V); the Makefile passes them all from `defaults.mk` |
| `check_scope.py` | capture | **present** — confirms the ps2000a driver loads and the 2408B is enumerated |
| `picosdk_runtime.py` | capture | **present** — helper, puts PicoSDK on the library path. No-op off macOS |
| `plot_trace.py` | capture / anywhere | **present** — `plot.png` from a session folder, with workload and burst intervals from `workload.log`; warns when the capture missed part of the workload |
| `fold_trace.py` | capture / anywhere | **present** — folds a trace on the burst period against a control period, `fold.png` |
| `burst.py` | gpu | **present** — standalone (torch only) on/off GPU load: `--gpus --size --load --lead --on --off --cycles` |
| `sweep.sh` | capture | **present** — unattended `make sweep`: every manifest line as one captured cell (capture + workload over ssh + plot), waits while others use the GPUs, ends on STOP / lost ssh / 3 failed captures |
| `check_sweep.py` | local | **present** — after `make sweep-fetch`: per cell, files, scope (samples, overflow, clipping), workload exit, signature found by correlation (clock shift, contrast), capture covers the workload, idle/measured power, step stalls, ms/token, other GPU quiet; standard library only (`python3 scripts/check_sweep.py results/<id>_sweep`) |
| `ood.py` | local | **present** — strict parameter-OOD evaluation of captured runs: random 2 s windows from the measured region, train on an interior batch x seq rectangle, test outside; QDA (RTX 55 features), Arsenal (raw windows) and their ensemble, for mode (2-way) and joint (8-way) labels; fits cached in `results/ood/_model_cache/` and reused (`--retrain` to refit). Needs `uv sync --extra analysis` |
| `power_features.py` | local | **present** — the RTX project's 131-feature window engine, copied verbatim so both studies use identical features |
| `run_session.sh` | capture | **present** — one `make run` session: log start, run the workload on the GPU host over ssh, log end, write `DONE`. Gets `GPU_HOST`, `GPU_DIR`, `WORKLOAD` from the Makefile; no defaults |
| `dummy_workload.py` | gpu | **present** — sleeps, no GPU use; tests the `make run` plumbing only. `--exit-code` tests failures |
| `capture.py` | capture | planned — streaming capture that stops on a STOP file, replacing the fixed window |
| `catalog.py` | gpu | **present** — the H100 model list and groups (`bridge`, `small`, `large`, `qwen_ladder`, `controls`, `all`), shared by the three below |
| `download_models.py` | gpu | **present** — fetch models into `HF_HOME` (safetensors only, sizes vs disk, gated models reported); `make download` |
| `preflight.py` | gpu | **present** — OOM boundary per model/mode/sequence: batch doubling + bisection, resumable jsonl, `--report` table; `make preflight` |
| `workload.py` | gpu | **present** — one measured cell for `make work_capture`; signature bursts built in (short, short, short, long), timestamped phases and steps in `workload.log`. See `EXPERIMENTS.md` |
| `align.py` | anywhere | planned — join the trace with the workload log, with a match score |

```bash
make capture CMD='~/.local/bin/uv run --no-sync python scripts/check_scope.py'
```

`picosdk` is in the base dependencies, so a plain `uv sync` is enough. What it
does *not* install is the PicoSDK **shared libraries**, which the wrapper loads
through ctypes — those have to be present system-wide on the capture host.
Without them `import picosdk` still succeeds and `picosdk.ps2000a` raises
`CannotFindPicoSDKError`.

---

## capture.py — what it has to get right

**Touch `ARMED` only after the driver has accepted the timebase.** The
orchestration blocks on that file so the scope is provably recording before the
first signature burst. Arming late silently truncates the sync marker and makes
the session unalignable.

**Stop early when `STOP` appears** rather than always running the full
duration. The caller sizes the window generously on purpose.

**Write `power_trace.csv` last, and atomically.** `make capture-stop` waits for
that file to exist as its completion signal, so a half-written file reads as a
finished one.

**Take every sensor parameter as an argument.** Never rely on argparse
defaults. On the RTX rig they are set for a different sensor and once produced a
424-million-sample capture, because the default rate was 100 kHz rather than
1 kHz. The clamp on the H100 has been reworked, so its zero point and
sensitivity are not assumed to match the RTX values either.

### Columns

Only `adc_count` is measured. Everything else follows from it plus constants
that belong in a sidecar next to the CSV:

```
sensor_voltage_v = adc_count × (input_range_v / 32512) − analog_offset_v
current_a        = (sensor_voltage_v − zero_current_voltage_v) / sensitivity
                   × direction / primary_turns
power_w          = current_a × supply_voltage_v
time_s           = row index × sample_interval_seconds
```

Verified lossless on the RTX traces to within 5e-10 W. Storing `adc_count` as
int16 plus those constants is also roughly 270× smaller than writing the derived
columns as text, which matters at these volumes.

---

## signature — also the sensor test

Built into `workload.py` (`--no-signature` to skip) rather than a separate
script; the notes below are the design.

Three short GPU bursts then one long one, with idle gaps. The asymmetry is the
point: a uniform pattern could be mistaken for a periodic training loop, while
"short short short long" fixes the direction and cannot match at the wrong
offset.

Each burst should be a large matmul bracketed by `torch.cuda.synchronize()` so
its edges are sharp. A burst that trails off is an edge the matcher has to guess.

Run on its own with the capture armed, this answers the question currently
blocking the rig: **if the bursts do not appear in the trace, the clamp is not
reading the GPU current.** See `Previous.md` §4.

---

## workload.py

One cell per session keeps the mapping from trace to label unambiguous. Axes:
model, mode, batch, sequence, new tokens, precision/TF32, and for training the
optimiser (and its kernel), gradient accumulation and gradient checkpointing;
for inference the KV cache and prefill logits.

Everything goes to stdout, one line per event led by a UNIX timestamp, which
`make work_capture` saves as `workload.log`. **That file is the only thing that
labels the trace.** Step end times are kept in memory during the measured
region and printed after it, so logging never lands inside the trace.

---

## align.py

Input is one session directory holding both halves:

```
results/<session>/
├─ power_trace.csv            from the capture host
└─ workload_intervals.jsonl   from the GPU host
```

The GPU host's timestamps and the capture start give a coarse estimate — good to
a few milliseconds with healthy NTP, enough to narrow the search. Inside that
window, cross-correlating the known burst pattern gives the real offset, and
that part does not depend on the clocks at all.

Output: `alignment.json` with the offset and a match score, and `intervals.csv`
with each phase as trace sample indices.

**The match score is not optional.** A low score means the capture armed late,
the clamp is not coupled, or the clocks drifted past the search window. All
three produce a trace that looks fine and would be labelled wrongly, and every
downstream conclusion rests on those labels.
