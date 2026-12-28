# H100 experiments

What to capture on the H100 and how it will be evaluated. It builds on
`Previous.md` (what the RTX 3090 established) and on
`gpu_power_consumption/H100_POWER_TRACE_EXPERIMENT_PLAN.md` (the October plan),
and turns both into cells that `scripts/workload.py` can run.

**Status:** plan. Batch values below are placeholders until the preflight
results are in. Every block's final grid comes from those results.

---

## 0. Before any capture

```bash
make pull && make sync                          # code and .venv on both hosts
make download-list MODELS=all                   # sizes vs free disk (~250 GiB total)
make download MODELS=bridge                     # detached; make gpu-tail to follow
make download MODELS='small large'
make gpu CMD='nvidia-smi'                       # free memory per GPU: sets the budget
make preflight PREFLIGHT_ARGS='bridge'          # detached, resumable, PREFLIGHT_MEM_GIB budget
make preflight PREFLIGHT_ARGS='small'
make preflight PREFLIGHT_ARGS='large --modes inference --new-tokens 8 128 1024'
make gpu-stop                                   # the moment someone else needs the GPUs
make preflight-report                           # largest batch that fit, per seq
make preflight-fetch                            # results/preflight/ here
```

- **Gated models** (Llama, Gemma, Mistral): accept the license on each model
  page, then log in once on the GPU host (`ssh` in, `uv run hf auth login`).
  Without that, the download reports those models and skips them.
- **Disk:** if the home quota is small, set `HF_HOME` in `config.mk` to a
  larger disk. Every GPU-host target exports it.
- **Offline runs:** `workload.py` and `preflight.py` run with `HF_HUB_OFFLINE=1`.
  A model that was not downloaded fails at once and never waits on the network
  during a capture.
- **Shared host:** other users' memory moves the OOM boundary, and preflight
  fills memory on purpose. It therefore always runs under a budget
  (`PREFLIGHT_MEM_GIB`, passed as `--mem-gib`; refused if that much is not free
  at start), so it cannot take memory other users' jobs need. Set the budget
  to what you will actually have during captures, and build the
  manifest **well inside** the boundary. The plan calls this "high but safe";
  as a working rule, at most about 80 % of the peak memory preflight measured.
- **Training preflight per optimizer:** AdamW, SGD and Adafactor differ in
  state size, so run the training sweep once per optimizer used in §5
  (`--optimizer sgd`, `--optimizer adafactor`). Do the same for `--grad-ckpt`.

Preflight answers, for each model, mode and sequence length: the largest batch
that fits, the peak memory at that batch, and the step time. The step time sets
how many steps fit in a 30 s window.

---

## 1. Commissioning (first hour on the rig)

| Run | Command | Question |
|---|---|---|
| idle 60 s | `make work_capture CMD='sleep 60' CAPTURE_S=70` | baseline, other users' load |
| clamp | `make sensor-test` | the folded p2p on the drive period beats the control |
| signature | any `workload.py` run | the four bursts show at the logged times |
| sampling | gpt2 training b4 s256, qwen2.5_0.5b decode b1 s128 new 1024, at `SAMPLE_HZ=10000` | what does 1 kHz lose? Downsample offline to 5/2/1 kHz and compare periods, PSD and classifier features |
| MIG / MPS | `make gpu CMD='nvidia-smi --query-gpu=index,mig.mode.current,compute_mode,power.limit --format=csv'` | decides how §7 is done |

Fix the sampling rate after this block, and keep it fixed for everything that
follows.

---

## 2. Bridge block: the RTX label set on the H100

The four RTX models × {training, inference}, with **the RTX settings exactly**,
so that any difference is the hardware:

```
--precision fp16 --new-tokens 64 --prefill-logits all --inputs prompt --seconds 30
```

Grid: the RTX cells first (batch 2–8 and 1–8, seq 32–512), then the extended
region the 3090 could not reach (batch up to 32; seq stays at most 512 because
of BERT's position limit).

### Evaluation splits (out of distribution)

All of these run on the same captures; they differ only in which runs go into
training and which are held out.

| Split | Train | Test | Question |
|---|---|---|---|
| **parameter OOD** (RTX headline) | batch {4,6} × seq {64..256} | everything outside that rectangle | same protocol as the RTX number, now on the H100 |
| **extrapolation OOD** | the RTX range (batch ≤ 8) | batch 12–32 | does the classifier extrapolate to loads it never saw? |
| **cross-hardware** | RTX corpus (`four_model_2s`) | H100 bridge | does anything transfer? It likely fails as is; then test with per-run normalised features and period features only |
| **session OOD** | sessions from day 1 / early | a later session, cells in a different order | drift, temperature, other users |
| **GPU OOD** | runs on GPU 0 | runs on GPU 1 | the clamp reads both cards, so does it matter which one does the work? |
| **background OOD** | runs where the other card was idle | runs with other users' jobs present (`gpus before/after` lines in `workload.log`) | robustness to the shared-server reality |

Report the joint 8-way result, mode-only, model-only, worst-case per cell and
normalized, as on the RTX (`gpu_power_consumption/RESEARCH_STATUS.md` §4). Keep
only cells where all 8 classes exist.

**FOCUS check:** on the RTX, 93–100 % of errors fell in batch ≥ 4, seq ≥ 192,
because power saturated at the 350 W cap. With 400 W per card and much more
compute, this block shows whether that collapse was a power-cap artefact.

---

## 3. Shared core and size / architecture ladders (H100 settings)

From here on the settings are the H100 defaults: `--precision bf16`,
`--prefill-logits last` (what `generate()` does), random ids.

| Block | Models | Mode | Cells |
|---|---|---|---|
| shared core | `small` group | training + inference | the common grid every model fits (from preflight), low / mid / high |
| Qwen size ladder | `qwen_ladder` (0.5–32 B) | inference | one shared cell per inference regime (§4); training up to 3 B |
| architecture ladder, small | Qwen 1.5/3 B, Llama 1/3 B, Gemma 1/4 B, Phi-3.5 | training + inference | matched cells |
| architecture ladder, large | Mistral 7 B, Qwen 7 B, Llama 8 B, Gemma 12 B | inference | matched cells |

OOD for these blocks:

- **size hold-out:** leave one Qwen size out and predict its size (regression or
  ordinal), or test whether it is placed between its neighbours
- **unseen model:** train on all but one architecture; is the held-out model
  "unknown", or confidently wrong?
- **parameter OOD** inside every block, exactly as in §2

---

## 4. Inference regimes

| Regime | seq | new tokens | prefill share | analogue |
|---|---|---|---|---|
| prefill-dominated | 8192 | 8 | ~99 % | RAG, long-document classification |
| balanced | 1024 | 128 | ~64 % | ordinary chat |
| decode-dominated | 128 | 1024 | ~3 % | reasoning chains |

Each regime is crossed with batch {1, mid, high} from preflight, and with
`--no-kv-cache` on one small and one 7 B model. Without the cache every token
re-runs the whole sequence. Use a short `--new-tokens` there, because that run
is quadratic.

OOD: **regime OOD**. Train on two regimes and test on the third. Is the model
still identified when the prefill/decode mix changes?

---

## 5. Training diagnostics (one axis at a time)

On one small model (qwen2.5_1.5b) and one ~3 B model (qwen2.5_3b); every other
setting is held at the shared-core value.

| Axis | Flag | Values | Expected effect |
|---|---|---|---|
| optimizer | `--optimizer` | adamw / sgd / adafactor | update-step memory traffic only |
| optimizer kernel | `--optimizer-impl` | foreach / loop / fused | same math, different kernels |
| gradient accumulation | `--grad-accum` | 1 / 2 / 4 / 8 | period only, not compute per micro-step |
| gradient checkpointing | `--grad-ckpt` | off / on | backward re-runs forward |
| precision | `--precision`, `--no-tf32` | bf16 / fp16 / fp32+tf32 / fp32 strict | tensor-core path |
| learning rate (negative control) | `--lr` | 1e-5 / 1e-4 | **must not** be separable |

**Negative controls** across blocks, which must not separate either:
`llama3.1_8b` vs `deepseek_r1_llama_8b` and `qwen2.5_7b` vs `deepseek_r1_qwen_7b`
(`controls` group). If one does separate, the measurement has picked up a
session artefact and not the workload.

---

## 6. Running a cell

```bash
make work_capture CAPTURE_S=90 CMD='uv run --no-sync python scripts/workload.py \
    --model qwen2.5_1.5b --mode training --batch 8 --seq 512 --seconds 30'
```

- One cell per capture. `workload.log` holds the config, the load, warmup,
  signature, idle and measured phases, every step's end time, the GPU snapshots
  and a JSON summary. `plot.png` shades the bursts and the measured region.
- **CAPTURE_S** must cover: 5 s arm delay + model load (a few s for small
  models, about a minute for 32 B) + warmup + about 6 s of signature + idle
  before + `--seconds` + idle after. `plot_trace.py` warns when the window was
  too short.
- **Unattended:** a manifest (`manifests/*.txt`) lists one cell per line, with
  an optional `capture_s=N` prefix. `make auth`, then `make sweep MANIFEST='…'`
  runs them all from the capture host, so the Mac can sleep. The sweep waits
  while anyone else has a process on the GPUs, stops on `make sweep-stop`, and
  `make sweep-fetch` copies the results here. The bridge block is in
  `manifests/bridge_*.txt` (64 training, 16 BERT inference, 48 decoder
  inference cells, each in a fixed shuffled order).
- **Budget:** about 75–90 s per small-model capture, so roughly 40 cells an
  hour. A 1–2 day window holds **at most** about 600–900 cells, including
  repeats. Prioritise in this order:
  1. §1 commissioning
  2. §2 bridge
  3. §3 shared core
  4. §3 Qwen ladder
  5. §3 architecture ladder
  6. §4 inference regimes
  7. §5 training diagnostics
  8. §7 concurrency

---

## 7. Later: not in workload.py yet

| What | Why it matters | Needs |
|---|---|---|
| concurrency / MPS | RTX: without MPS, accuracy fell about 74 points; paired cards make sharing the normal case | two workloads at once, MPS on/off, one or two cards |
| `torch.compile` + CUDA graphs | real deployments run compiled; every RTX capture was eager | `--compile` flag |
| fp8, FlashAttention-3, quantization | H100-only paths | separate study, separate labels |
| manifest runner | one long capture for many cells cuts the per-capture overhead | streaming `capture.py` (README "Next") |
