# What came before, and what the H100 is for

Everything here was measured on a single RTX 3090 in the `gpu_power_consumption`
repository. This file is the short version: the findings that constrain how the
H100 work has to be set up, and what the H100 is supposed to answer.

---

## 1. The question

Infer which GPU workload is running — which model, and training versus
inference — from the external 12 V PCIe cable current alone.

| | RTX phase |
|---|---|
| Sensor | HSTS016L-100A Hall clamp, 2.5 V at 0 A, 6.25 mV/A |
| Scope | PicoScope 2408B, 500 mV range, −2.5 V analog offset |
| Sampling | 1 kHz |
| GPU | RTX 3090, 24 GB, 350 W enforced limit |

The attacker is assumed **not** to control the workload's parameters, so the
headline number is always from a strict parameter hold-out: train on an interior
rectangle of the (batch, sequence) grid and test everywhere outside it. Random
80:20 splits leak, because windows from the same run land on both sides.

---

## 2. What was measured

| Corpus | Runs | What |
|---|---|---|
| `four_model_2s` | 1,372 runs / 19,070 windows | The main corpus. 8 classes: `{bert_base, gpt2, pythia_410m, qwen2.5_0.5b} × {inference, training}` over a 128-cell (batch, sequence) grid |
| `mixed_sat`, `mixed_unsat` | 256 runs | Concurrent workloads: one target beside one interferer, 9 interferer types, matched clean control for every mixture |
| `snr_*` | 152 runs | The MPS-versus-saturation 2×2 |
| `mps_*` | 413 runs | The nine-interferer sweep repeated with MPS on |

Classifiers: a regularised QDA over 131 hand-built features, a 1-D CNN on raw
windows, and aeon's Arsenal / FCN / ResNet / InceptionTime family.

---

## 3. The five findings that shape the H100 setup

### Context switching matters more than saturation

Two separate things stop two concurrent workloads from adding up, and they look
opposite in the trace:

| Mechanism | Signature |
|---|---|
| **Context switching** — without CUDA MPS each process owns a CUDA context and the driver time-slices between them | power **exceeds** the linear sum, by up to 25 % |
| **Compute saturation** — the SMs are already full | power **falls short** of the linear sum, or stops responding to the interferer |

At matched signal-to-noise, 8-way accuracy:

| | MPS on | MPS off |
|---|---|---|
| Unsaturated | QDA 97.4 / Arsenal 100.0 | QDA 23.4 / Arsenal 25.2 |
| Saturated | QDA 76.9 / Arsenal 73.6 | QDA 0.0 / Arsenal 0.0 |

Saturation alone costs about 20 points. Running without MPS costs about 74.
Both together land below the 12.5 % random baseline.

**Why it matters here.** Whether MPS can be enabled on the H100 is a
first-order question, not a detail. The H100 NVL pairs cards and a shared GPU is
the normal case rather than the exception, so this axis decides whether
concurrent workloads stay separable at all.

Also: **`utilization.gpu` is not a saturation indicator.** It counts time with
any kernel resident, so switch churn inflates it — 94–97 % utilisation led to a
wrong "saturated" label on a whole capture campaign. Additivity, measured power
over `idle + (target − idle) + (interferer − idle)`, is the test that works.

### Iteration period carries information amplitude does not

Per-class iteration periods spanned **7 to 1085 samples** at 1 kHz. Within a
fixed grid cell, 1-NN on the period alone separates all 8 classes. The existing
autocorrelation features correlated with the true period at **r = −0.04** — the
information was simply absent from the feature set.

Adding it helped most where the classifier was weakest: cutting windows on
iteration boundaries and re-injecting the period as a channel moved FCN from
49.5 % to 78.4 % in the hardest region, while *costing* Arsenal 12 points,
because ROCKET's dilated kernels already supply that invariance.

### That signature compresses by 3.6× on the H100

HBM3 is about 3.6× faster than the 3090's GDDR6X, so every time-axis signature
shrinks by the same factor.

An AdamW update step is pure memory traffic — 28 bytes per parameter, no compute
— so its duration is a near-direct read-out of the parameter count:

| Model | 3090 | H100 | samples at 1 kHz |
|---|---|---|---|
| bert_base | 3.3 ms | 0.9 ms | 3 → **1** |
| qwen2.5_0.5b | 14.8 ms | 4.1 ms | 15 → **4** |
| qwen2.5_3b | 92 ms | 26 ms | 92 → 26 |
| llama3.1_8b | 240 ms | 67 ms | 240 → 67 |

A single inference decode step is also bandwidth-bound and lands at 0.36 ms for
a 0.5 B model on the H100.

**Why it matters here.** 1 kHz may not be enough on the H100 for the small
models. That is why the sampling rate is a parameter in this repository and not
a constant, and why the sampling-rate sweep is the first block to run.

It also means the 15 ms moving average that the RTX period estimator needs —
without it the estimator locks onto PSU switching ripple — would erase these
signatures entirely. It has to be re-tuned against a measured ripple spectrum.

### Errors concentrate, and the cause is physical

On the single-workload grid, errors pile into `batch ≥ 4` and `seq ≥ 192`: eight
cells holding **93–100 % of every classifier's errors**, while the rest of the
grid runs 98–100 %. At 2048 tokens the bert-gpt2 mean power separation collapses
from **83 W to 3.6 W**.

Not a class-prior artefact: the weak corner has 18 training runs against the
strong corner's 52, and explicitly balancing them did not move the result.

**Why it matters here.** With far more power headroom the H100 may not collapse
in the same place — which would make the H100 numbers better *and* show the 3090
conclusions to be hardware-specific. Answering that needs the same cells
re-measured, which is why a bridge block exists in the plan below.

### The clamp reads a partial view by construction

The PCIe slot supplies 17–40 W depending on load and is outside the clamp, so
cable and board figures are not interchangeable. Adding one measurement's idle
to the other's above-idle value only happens to work mid-range.

---

## 4. What is different about this rig

| | RTX | H100 |
|---|---|---|
| Machines | one — workload and capture in the same process | **two** — H100 server and a separate Linux desktop with the scope |
| Trace labelling | automatic, same process | needs timestamps plus a sync pattern |
| Clamp | one PCIe cable | **twelve +12 V conductors**, three per connector across four VGAPWR connectors |
| Per-GPU resolution | n/a, one card | **none** — the clamp reads the sum for all cards those connectors feed |
| Power limit | 350 W | 400 W per card, ASUS ESC4000A-E12 chassis |
| Memory | 24 GB | 94 GB per card |

Two consequences the RTX work never had to handle:

1. **Alignment is now a real problem.** See `README.md`; it is why the signature
   burst pattern exists.
2. **Sensor validation is blocked.** The clamp is installed and the scope reads
   it, so the sensor is powered and the signal path works. But with the server
   on and idle the trace sits at the zero-current level, and on the RTX an idle
   GPU produced about 48 mV of offset — roughly 7.7 A. Either the split core did
   not close around the twelve-wire bundle, or the reworked sensor's zero point
   shifted. Telling those apart needs the current to *change*, which needs the
   ability to run something on the server.

---

## 5. What the H100 is for

### The constraint

Access may come only once; the realistic measurement window is one to two days.
At roughly 81 s per capture that is about 440 runs a day, so the axes have to be
prioritised rather than crossed.

A dry run without instrumentation was requested, purely to find which cells hit
out-of-memory, so the real session is not spent discovering that. An offline
VRAM estimator calibrated against 2,094 RTX captures (median predicted/measured
1.01) narrows roughly 7,700 candidate cells to about 1,300 worth testing.

### Hard limits already established

| | |
|---|---|
| Full fine-tuning of an 8 B model | does **not** fit in 94 GB even with Adafactor and gradient checkpointing (87.6 GiB, 94 % of budget). Training ceiling is near 3 B |
| `bert_base` sequence length | capped at **512** by its position embeddings, so the existing 8-class label set cannot share a sequence axis above that |
| `gpt2` | capped at 1024, `pythia_410m` at 2048 |
| 7 B+ training | needs the optimiser axis, so `--optimizer` is a prerequisite rather than a nice-to-have |

### Blocks, in the order they should run

**Sampling rate first.** 1/5/10 kHz over the legacy classes. If 1 kHz turns out
insufficient, every later block has to be captured differently — finding that
out last means recapturing everything.

**Bridge block.** The RTX cells re-measured exactly: the four legacy models,
both modes, batch 2–8, sequence 64–512. Without it, every H100 difference is
ambiguous between hardware and workload. This is the block that answers whether
the error concentration above is a power-cap artefact.

**Extended grid.** The region the 3090 could not reach. The legacy classes'
shared ceiling rises from batch 8 to batch 32; sequence stays at 512 because of
bert.

**Model ladders.** Qwen2.5 at 0.5/1.5/3/7/14 B holds the architecture fixed and
varies size; the 7–8 B group (qwen2.5_7b, llama3.1_8b, mistral_7b,
deepseek_r1_qwen_7b, phi3.5_mini) holds size roughly fixed and varies
architecture. Together they separate "identifies the architecture" from
"identifies the size".

**Training axes.** One iteration is forward, loss, backward, optimiser step.
The first three are compute-bound and the last is pure memory traffic, so the
trace is a two-level square wave, and each axis moves one part of it:

| Axis | What it changes |
|---|---|
| optimiser: sgd / adamw / adafactor | update-step traffic only — 20, 28, 12 bytes per parameter. Forward and backward are identical |
| gradient accumulation: 1/2/4/8 | **period only.** Same compute per step, same memory. The cleanest test of the period finding |
| gradient checkpointing | backward re-runs forward, so the backward plateau gains sub-structure |
| precision: fp32 / fp16 / bf16 | fp32 skips the tensor cores |

The optimiser axis needs models of 3 B or more: at 0.5 B the update step is four
samples at 1 kHz on the H100, so the axis is unmeasurable.

**Inference axes.** Inference is not stationary — a prefill over the whole
prompt, then many single-token decode steps that are bandwidth-bound and draw
much less. The primary axis is the ratio between them:

| Regime | seq | max_new_tokens | prefill share | Real-world analogue |
|---|---|---|---|---|
| prefill-dominated | 8192 | 8 | 99.2 % | RAG, long-document classification |
| balanced | 1024 | 128 | 63.8 % | ordinary chat |
| decode-dominated | 128 | 1024 | 2.8 % | reasoning models' long chains of thought |

Plus **KV cache on/off**, which changes the per-token compute profile completely
without changing the model or its output, and model size, which sets the decode
step period directly: 4.5 ms at 7 B, 8.8 ms at 14 B, 19.6 ms at 32 B.

**Concurrency.** The axis the 3090 cannot provide: one job, two jobs on one
card, one job per card, and MIG partitions if they are enabled. Whether MIG is
on changes how the MPS findings transfer, so it has to be checked first.

**H100-only axes.** fp8 tensor cores, FlashAttention-3, and `torch.compile` with
CUDA graphs. The last is the most interesting: real deployments run compiled with
CUDA graphs, which removes kernel-launch gaps and smooths the trace, while every
RTX capture was eager. That gap is the realism of the whole threat model.

**Negative controls.** Two things that must *not* be distinguishable:

- learning rate — identical operations, so any apparent signal means leakage
- `llama3.1_8b` versus `deepseek_r1_llama_8b` — identical architecture, only the
  weights differ

If either separates, the measurement has picked up a session artefact such as
temperature drift rather than the workload.
