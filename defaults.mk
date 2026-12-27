# Team defaults for the Makefile, tracked in git. Every host, path, scope
# setting and workload lives here; the Makefile and the scripts get them from
# this file. Change a default here only when it is true for everyone (a new
# sensor calibration, say) and commit it.
#
# Precedence, lowest first:
#   defaults.mk   this file, tracked: the team's defaults
#   config.mk     yours, gitignored, optional: only the lines you change,
#                 e.g. your own ssh aliases (see the template below)
#   command line  one run only, e.g.  make sensor-test SAMPLE_HZ=10000
#
# config.mk template -- create it next to the Makefile with any of:
#   GPU_HOST     = my-h100
#   CAPTURE_HOST = my-capture-box
#   GPU_DIR      = ~/projects/gpu_power_h100
#   CAPTURE_S    = 90
#
# Quoting: CMD travels inside "..." so it may not contain " or $. WORKLOAD and
# GPU_DIR travel inside '...' within that, so they may not contain ' either.

# --------------------------------------------------------------------------
# Hosts: ssh aliases from ~/.ssh/config
# --------------------------------------------------------------------------
# GPU_HOST must exist in the ~/.ssh/config of BOTH this machine and
# CAPTURE_HOST, because the capture host connects to it on its own (make run).
# There it also needs ControlMaster/ControlPersist so `make auth` can leave a
# connection open for the sessions to reuse.
GPU_HOST     = ut-h100
CAPTURE_HOST = ut-linux

# Repo checkout on each host. Leave a leading ~ as it is: each host expands it
# to its own home.
GPU_DIR      = ~/work/gpu_power_h100
CAPTURE_DIR  = ~/work/gpu_power_h100

# --------------------------------------------------------------------------
# Python environment
# --------------------------------------------------------------------------
# uv by full path: a command sent over ssh never reaches the line in ~/.bashrc
# that puts ~/.local/bin on PATH.
UV           = ~/.local/bin/uv

# Hugging Face cache on GPU_HOST (models, ~250 GiB for every group). Empty means
# the default ~/.cache/huggingface; point it at a big disk if home is small.
# Every GPU-host target exports it, so downloads and runs see the same cache.
HF_HOME      =

# What `make sync` installs on GPU_HOST on top of the base dependencies.
# uv sync removes any extra it is not given, so keep this matching what the
# GPU host needs (--extra gpu for torch).
GPU_EXTRAS   = --extra gpu

# --------------------------------------------------------------------------
# Scope and sensor (scripts/power_capture.py). Every value is passed
# explicitly; the script has no defaults to fall back on.
# --------------------------------------------------------------------------
# 1000 Hz is what every RTX capture used (669 of 669 metadata files).
SAMPLE_HZ         = 1000
SCOPE_CHANNEL     = A
# 500MV with -2.1 V offset spans 1.6-2.6 V. At -2.5 V (2.0-3.0 V) it clipped at
# 2.0 V, because the reversed clamp reads more current as LOWER voltage.
INPUT_RANGE       = 500MV
ANALOG_OFFSET_V   = -2.1
# HSTS016L-100A nominal: 2.5 V at 0 A, 6.25 mV/A. Not yet re-measured on the
# reworked sensor with the clamp off a cable.
ZERO_CURRENT_V    = 2.5
SENSITIVITY_V_PER_A = 0.00625
SUPPLY_V          = 12
# -1: the clamp sits reversed on the H100 cables. 1 if it is ever flipped.
CURRENT_DIRECTION = -1
PRIMARY_TURNS     = 1

# --------------------------------------------------------------------------
# Workloads
# --------------------------------------------------------------------------
# make run: what GPU_HOST runs during a session, from GPU_DIR. --no-sync means
# a session never changes the environment, only `make sync` does.
WORKLOAD     = $(UV) run --no-sync python scripts/dummy_workload.py --seconds 60

# make sensor-test / work_capture: capture window in seconds. Must outlast
# torch start-up plus the whole run (plot_trace.py warns when it did not).
CAPTURE_S    = 160

# make sensor-test: the on/off rhythm burst.py runs. BURST_PERIOD must equal
# --on + --off, and CAPTURE_S must cover about 20 s + cycles x period.
BURST_ARGS   = --gpus 0 --size 4096 --load 0.5 --lead 5 --on 2 --off 2 --cycles 30
BURST_PERIOD = 4

# make download: model or group names from scripts/catalog.py
# (bridge, small, large, qwen_ladder, controls, all).
MODELS       = bridge

# make preflight: arguments to scripts/preflight.py, e.g.
#   PREFLIGHT_ARGS='small --modes training --optimizer adafactor'
# Results accumulate (and resume) in results/preflight/$(PREFLIGHT_TAG).jsonl on
# GPU_HOST; a different setting adds new probes to the same file.
PREFLIGHT_ARGS = bridge --max-batch 32
PREFLIGHT_TAG  = h100

# GPU memory preflight may use, in GiB; always passed as --mem-gib. Preflight
# fills memory up to this on purpose, so on a shared GPU keep it well below what
# `make gpu CMD='nvidia-smi'` shows free (it refuses a budget that is not free).
# A different budget is a separate sweep in the same jsonl.
PREFLIGHT_MEM_GIB = 40
