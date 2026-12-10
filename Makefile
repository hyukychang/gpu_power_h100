# Runs a power-trace session across two machines.
#
#   GPU host      runs the workload. Will be the H100 NVL server; for now the
#                 RTX box stands in for it.
#   CAPTURE host  runs the PicoScope that reads the current clamp.
#
# ===========================================================================
#  THE ONLY THINGS YOU EDIT ARE THE TWO BLOCKS MARKED `EDIT`.
#  Everything under `Wiring` just sends those commands over SSH.
# ===========================================================================
#
#   make help                 target list
#   make doctor               print the resolved config, run nothing
#   make test-remote          write a file on each host -- proves SSH and paths
#   make sh HOST=gpu CMD='…'  run anything on one host
#   make session              the full flow

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:
.DEFAULT_GOAL := help

# The handshake loops need `.ONESHELL`, added in GNU Make 3.82. macOS ships
# 3.81, so fail with an actionable message instead of a confusing one.
ifeq ($(filter-out 3.%,$(MAKE_VERSION)),)
$(error GNU Make 4.0+ required, found $(MAKE_VERSION). \
Run on a Linux host, or on macOS: brew install make && use gmake)
endif

-include config.env

# ===========================================================================
# EDIT 1 -- machines
# ===========================================================================
#
# Use host aliases from ~/.ssh/config so user, key and port live in one place.
# Leave a *_SSH empty to run that side on the machine you invoke make from.

GPU_SSH     ?= ssh ut-rtx
CAPTURE_SSH ?= ssh ut-linux

GPU_DIR     ?= ~/gpu_power_h100
CAPTURE_DIR ?= ~/gpu_power_h100

# ===========================================================================
# EDIT 2 -- the command each host runs at each step
# ===========================================================================
#
# This is the important block. Every target below does nothing but send one of
# these over SSH from the repo root, so you control exactly what runs on each
# machine by editing one line -- here, in config.env, or on the command line:
#
#     make session CMD_WORKLOAD='python scripts/my_experiment.py --foo'
#
# Two constraints, because each value is wrapped in double quotes for ssh:
#   * at most one layer of single quotes
#   * no `$`, or the local shell expands it before ssh sees it
# Point the value at a script and neither matters.

# -- capture host ----------------------------------------------------------

# Is the PicoScope there?
CMD_SCOPE_CHECK   ?= uv run --extra pico python scripts/check_scope.py

# Start recording. Must touch ARMED once it is actually recording, and must
# stop and write power_trace.csv when STOP appears. Until scripts/capture.py
# exists this placeholder plays out the same handshake with date and echo.
CMD_CAPTURE_START ?= nohup bash -c \
                     'date +%s.%N > $(SESSION_REL)/ARMED; \
                      for _ in {1..1500}; do [ -f $(SESSION_REL)/STOP ] && break; sleep 0.2; done; \
                      echo time_s,power_w > $(SESSION_REL)/power_trace.csv; \
                      echo 0.0,0.0 >> $(SESSION_REL)/power_trace.csv' \
                     > $(SESSION_REL)/capture.log 2>&1 &

# -- GPU host --------------------------------------------------------------

# Are the GPUs there and idle?
CMD_GPU_CHECK     ?= nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw \
                     --format=csv,noheader

# The sync burst pattern. -> scripts/signature.py
CMD_SIGNATURE     ?= echo signature $$(date +%s.%N) >> $(SESSION_REL)/placeholder_events.log

# The measured workload. -> scripts/workload.py
CMD_WORKLOAD      ?= echo main $$(date +%s.%N) >> $(SESSION_REL)/placeholder_events.log

# -- anywhere --------------------------------------------------------------

# Joins the trace with the workload log. -> scripts/align.py
CMD_ALIGN         ?= echo "align not implemented yet"

# ===========================================================================
# Wiring. You should not need to edit below here.
# ===========================================================================

# One session id shared by both machines so their outputs can be joined.
#
# The second line matters. `?=` creates a *recursively expanded* variable, so
# `$(shell date ...)` would re-run on every reference and the id would change
# whenever two references straddled a second boundary -- the capture and the
# workload would then write to different directories. Assigning it back with
# `:=` snapshots it once, while still honouring a value from the command line
# or config.env.
SESSION     ?= $(shell date -u +%Y%m%dT%H%M%SZ)
SESSION     := $(SESSION)

# Relative for the remote commands, absolute for the handshake tests and scp.
SESSION_REL := results/$(SESSION)
GPU_OUT     := $(GPU_DIR)/$(SESSION_REL)
CAPTURE_OUT := $(CAPTURE_DIR)/$(SESSION_REL)
LOCAL_OUT   := $(SESSION_REL)

# A sub-make re-evaluates `$(shell date ...)`, so SESSION has to be passed down
# or the capture and the workload would write to different directories.
SUB = $(MAKE) --no-print-directory SESSION='$(SESSION)'

# How to invoke a command on each side. An empty *_SSH means "this machine",
# and `bash -c` takes the same single-string argument ssh does, so every recipe
# works unchanged either way.
GPU_RUN     = $(if $(strip $(GPU_SSH)),$(GPU_SSH),bash -c)
CAPTURE_RUN = $(if $(strip $(CAPTURE_SSH)),$(CAPTURE_SSH),bash -c)

ARM_TIMEOUT_S ?= 30

.PHONY: help doctor preflight test-remote sh gpu-sh capture-sh dirs session \
        capture-start workload capture-stop collect align status clean

help:
	@echo "Power-trace session across two machines."
	@echo
	@echo "  make doctor        Print the resolved config. Runs nothing."
	@echo "  make test-remote   Write a file on each host. Proves SSH and paths."
	@echo "  make preflight     Scope check on capture, nvidia-smi on gpu."
	@echo "  make dirs          Create results/<session>/ on both machines."
	@echo "  make session       dirs -> arm -> signature -> workload -> stop ->"
	@echo "                     collect -> align."
	@echo "  make status        Recent sessions on both machines."
	@echo "  make clean         Remove locally collected sessions."
	@echo
	@echo "Run anything on one host, from its repo root:"
	@echo "  make sh HOST=gpu     CMD='nvidia-smi'"
	@echo "  make sh HOST=capture CMD='ls -la results'"
	@echo "  make gpu-sh CMD='…'        make capture-sh CMD='…'"
	@echo
	@echo "Run one step on its own:"
	@echo "  make capture-start    make workload    make capture-stop"
	@echo
	@echo "Override any step's command:"
	@echo "  make workload CMD_WORKLOAD='python scripts/my_experiment.py'"
	@echo
	@echo "Other:"
	@echo "  make session SESSION=20261210T120000Z    # reuse an id"
	@echo "  make session CAPTURE_SSH=                # capture side local"
	@echo "  make session GPU_SSH='ssh h100'          # once H100 is reachable"

doctor:
	@echo "session   $(SESSION)"
	@echo "gpu       [$(GPU_SSH)] $(GPU_DIR)"
	@echo "capture   [$(CAPTURE_SSH)] $(CAPTURE_DIR)"
	@echo "output    gpu     $(GPU_OUT)"
	@echo "          capture $(CAPTURE_OUT)"
	@echo "          local   $(LOCAL_OUT)"
	@echo
	@echo "commands:"
	@echo "  scope check  $(CMD_SCOPE_CHECK)"
	@echo "  gpu check    $(CMD_GPU_CHECK)"
	@echo "  signature    $(CMD_SIGNATURE)"
	@echo "  workload     $(CMD_WORKLOAD)"
	@echo "  align        $(CMD_ALIGN)"

# ---------------------------------------------------------------------------
# Poking at the hosts
# ---------------------------------------------------------------------------

# `make sh HOST=gpu CMD='...'` -- one entry point for both machines.
sh:
	@test -n "$(CMD)" || { echo "usage: make sh HOST=gpu|capture CMD='...'" >&2; exit 2; }
	case "$(HOST)" in
	    gpu)     $(GPU_RUN) "cd $(GPU_DIR) && $(CMD)" ;;
	    capture) $(CAPTURE_RUN) "cd $(CAPTURE_DIR) && $(CMD)" ;;
	    *)       echo "HOST must be gpu or capture, got '$(HOST)'" >&2; exit 2 ;;
	esac

gpu-sh:
	@$(SUB) sh HOST=gpu CMD='$(CMD)'

capture-sh:
	@$(SUB) sh HOST=capture CMD='$(CMD)'

# Smallest possible proof that SSH, the paths and write permissions all work.
# Useful before the scope and the H100 are reachable.
test-remote:
	@echo "-- writing a file on each host"
	$(GPU_RUN) "mkdir -p $(GPU_DIR)/results && date -u +%FT%TZ > $(GPU_DIR)/results/.reachable-gpu"
	$(CAPTURE_RUN) "mkdir -p $(CAPTURE_DIR)/results && date -u +%FT%TZ > $(CAPTURE_DIR)/results/.reachable-capture"
	@echo "-- reading them back"
	echo -n "gpu      $$($(GPU_RUN) "hostname"): "
	$(GPU_RUN) "cat $(GPU_DIR)/results/.reachable-gpu"
	echo -n "capture  $$($(CAPTURE_RUN) "hostname"): "
	$(CAPTURE_RUN) "cat $(CAPTURE_DIR)/results/.reachable-capture"

preflight:
	@echo "== capture host =="
	$(CAPTURE_RUN) "cd $(CAPTURE_DIR) && $(CMD_SCOPE_CHECK)"
	@echo "== gpu host =="
	$(GPU_RUN) "cd $(GPU_DIR) && $(CMD_GPU_CHECK)"

# ---------------------------------------------------------------------------
# A session
# ---------------------------------------------------------------------------

dirs:
	@echo "-- creating $(SESSION_REL) on both machines"
	$(CAPTURE_RUN) "mkdir -p $(CAPTURE_OUT)"
	$(GPU_RUN) "mkdir -p $(GPU_OUT)"
	$(CAPTURE_RUN) "ls -ld $(CAPTURE_OUT)"
	$(GPU_RUN) "ls -ld $(GPU_OUT)"

session:
	@echo "=== session $(SESSION) ==="
	$(SUB) dirs
	$(SUB) capture-start
	trap "$(SUB) capture-stop" EXIT
	$(SUB) workload
	trap - EXIT
	$(SUB) capture-stop
	$(SUB) collect
	$(SUB) align
	@echo
	@echo "=== done: $(LOCAL_OUT) ==="

# The capture must be recording before the first signature burst, or the sync
# marker is clipped and the session cannot be aligned. ARMED is touched only
# once recording has started, so this is a handshake and not a sleep.
capture-start:
	@echo "-- arming capture"
	$(CAPTURE_RUN) "mkdir -p $(CAPTURE_OUT) && rm -f $(CAPTURE_OUT)/ARMED $(CAPTURE_OUT)/STOP"
	$(CAPTURE_RUN) "cd $(CAPTURE_DIR) && $(CMD_CAPTURE_START)"
	@echo "-- waiting for ARMED (timeout $(ARM_TIMEOUT_S) s)"
	for i in $$(seq 1 $$(( $(ARM_TIMEOUT_S) * 4 ))); do
	    if $(CAPTURE_RUN) "test -f $(CAPTURE_OUT)/ARMED"; then
	        echo "-- armed at $$($(CAPTURE_RUN) "cat $(CAPTURE_OUT)/ARMED")"
	        exit 0
	    fi
	    sleep 0.25
	done
	echo "FAILED: capture never armed. Log:" >&2
	$(CAPTURE_RUN) "cat $(CAPTURE_OUT)/capture.log" >&2 || true
	exit 1

# Both steps append events with a UNIX timestamp. That log is what labels the
# trace, so it is written incrementally: a crash still leaves what ran usable.
workload:
	@echo "-- signature"
	$(GPU_RUN) "mkdir -p $(GPU_OUT) && cd $(GPU_DIR) && $(CMD_SIGNATURE)"
	@echo "-- main workload"
	$(GPU_RUN) "cd $(GPU_DIR) && $(CMD_WORKLOAD)"

# Idempotent, so the EXIT trap can run after the explicit call.
capture-stop:
	@if $(CAPTURE_RUN) "test -f $(CAPTURE_OUT)/power_trace.csv"; then
	    echo "-- capture already finished"
	    exit 0
	fi
	echo "-- stopping capture"
	$(CAPTURE_RUN) "touch $(CAPTURE_OUT)/STOP"
	for i in $$(seq 1 120); do
	    if $(CAPTURE_RUN) "test -f $(CAPTURE_OUT)/power_trace.csv"; then
	        echo "-- trace written"
	        exit 0
	    fi
	    sleep 0.5
	done
	echo "WARNING: no trace after 60 s" >&2

# Copies one side's output into LOCAL_OUT: scp when remote, cp when local, and
# nothing when the source already is the destination.
define pull
	if [[ -n "$(2)" ]]; then
	    scp -q -r "$(lastword $(2)):$(1)/*" $(LOCAL_OUT)/
	elif [[ "$$(cd $(1) && pwd -P)" == "$$(cd $(LOCAL_OUT) && pwd -P)" ]]; then
	    echo "-- $(1) is already the destination"
	else
	    cp -r $(1)/* $(LOCAL_OUT)/
	fi
endef

collect:
	@echo "-- collecting into $(LOCAL_OUT)"
	mkdir -p $(LOCAL_OUT)
	$(call pull,$(CAPTURE_OUT),$(CAPTURE_SSH))
	$(call pull,$(GPU_OUT),$(GPU_SSH))
	ls -la $(LOCAL_OUT)

align:
	@echo "-- aligning"
	$(CMD_ALIGN)

# ---------------------------------------------------------------------------

status:
	@echo "== capture host =="
	$(CAPTURE_RUN) "ls -1t $(CAPTURE_DIR)/results 2>/dev/null | head -10" || true
	@echo "== gpu host =="
	$(GPU_RUN) "ls -1t $(GPU_DIR)/results 2>/dev/null | head -10" || true
	@echo "== local =="
	@ls -1t results 2>/dev/null | grep -v '^\.gitkeep$$' | head -10 || echo "  (none)"

clean:
	@echo "Removes locally collected sessions only. The hosts keep theirs."
	@ls -1 results 2>/dev/null | grep -v '^\.gitkeep$$' || echo "  (none)"
	@read -r -p "Remove all of the above? [y/N] " a; [[ "$$a" == "y" ]] || exit 0
	find results -mindepth 1 -not -name .gitkeep -delete
