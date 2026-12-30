# Drive the two hosts from this machine.
#
#   make pull                 git pull on both hosts
#   make sync                 build or update .venv on both hosts with uv
#   make check                git HEAD and uv here and on both hosts, and whether
#                             the capture host's connection to the GPU host is open
#   make auth                 open that connection (a Duo login may pop up here)
#   make run                  one session: start, then wait for it to end
#   make start                start a session on the capture host; returns at once
#   make wait SESSION=<id>    block until that session is DONE, then show it
#   make status               latest events of every session on the capture host
#   make sensor-test          scope records while GPU_HOST runs burst.py; plots
#                             and folds it, copies results/<SESSION>_sensor/ here
#   make work_capture CMD='uv run python scripts/x.py --args' [CAPTURE_S=120]
#                             run CMD on GPU_HOST while CAPTURE_HOST records;
#                             copies results/<SESSION>_work/ here
#
#   make pair GPU0='--model gpt2 --mode training --batch 8 --seq 256 ...' GPU1=idle
#                             one cell with a workload on each GPU at once
#                             (scripts/pair.py; either side may be idle);
#                             many cells: make sweep MANIFEST=manifests/pair_mixed.txt
#
#   make download-list        models in MODELS, their size, free disk (no download)
#   make download [MODELS=all]   fetch them into HF_HOME on GPU_HOST, detached
#   make preflight [PREFLIGHT_ARGS='small --modes training']
#                             OOM boundary per model/mode/sequence, detached
#   make download-check       which of MODELS are complete in HF_HOME (offline)
#   make preflight-report     table of the largest batch that fit, from GPU_HOST
#   make preflight-fetch      copy results/preflight/ here
#   make gpu-tail             what download/preflight are doing right now
#   make gpu-stop             stop this account's download/preflight/workload/burst
#
#   make sweep MANIFEST='manifests/a.txt manifests/b.txt'
#                             unattended: the capture host runs every cell itself,
#                             so this machine can sleep; needs make auth first
#   make sweep-status / sweep-stop / sweep-fetch
#
#   make                      hostname and pwd on both hosts
#   make mkdir-tmp / rm-tmp   create / remove tmp/ on both hosts
#   make gpu     CMD='ls -la' run anything on the GPU host
#   make capture CMD='ls -la' run anything on the capture host
#
# Who runs what in a session:
#
#   this machine  `make start` sends one ssh to CAPTURE_HOST and is done. It
#                 can sleep or disconnect from then on.
#   CAPTURE_HOST  scripts/run_session.sh: logs start, runs WORKLOAD on GPU_HOST
#                 over ssh, logs end, writes DONE.
#   GPU_HOST      runs WORKLOAD from GPU_DIR.
#
# Every recipe is plain ssh, so this runs with the GNU Make 3.81 that ships
# with macOS. Settings are in defaults.mk; override them in config.mk.

# --------------------------------------------------------------------------
# Settings: defaults.mk (shared, tracked), then config.mk (yours, gitignored).
# Nothing below this line should need editing.
# --------------------------------------------------------------------------
include defaults.mk
-include config.mk

# Built from the settings so every scope and sensor value is passed explicitly.
CAPTURE_ARGS = --sampling-frequency-hz $(SAMPLE_HZ) --channel $(SCOPE_CHANNEL) \
	--input-range $(INPUT_RANGE) --analog-offset-v $(ANALOG_OFFSET_V) \
	--zero-current-voltage-v $(ZERO_CURRENT_V) --sensor-sensitivity-v-per-a $(SENSITIVITY_V_PER_A) \
	--supply-voltage-v $(SUPPLY_V) --current-direction $(CURRENT_DIRECTION) \
	--primary-turns $(PRIMARY_TURNS)

# Prefix for every command that touches the Hugging Face cache on GPU_HOST.
GPU_ENV = $(if $(HF_HOME),export HF_HOME=$(HF_HOME) && ,)

# LogLevel=ERROR hides the login banner each connection would print.
SSH = ssh -o LogLevel=ERROR

# A fresh id per make invocation, so `make run` uses one id for start and wait.
SESSION := $(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: hello mkdir-tmp rm-tmp gpu capture pull sync check auth run start wait status sensor-test work_capture \
	download-list download download-check preflight preflight-report preflight-fetch gpu-tail gpu-stop \
	sweep sweep-status sweep-stop sweep-fetch pair

hello:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && hostname && pwd"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && hostname && pwd"

mkdir-tmp:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && mkdir -p tmp"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && mkdir -p tmp"

rm-tmp:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && rmdir tmp"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && rmdir tmp"

gpu:
	@test -n "$(CMD)" || { echo "usage: make gpu CMD='...'"; exit 2; }
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(GPU_ENV)$(CMD)"

capture:
	@test -n "$(CMD)" || { echo "usage: make capture CMD='...'"; exit 2; }
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && $(CMD)"

# --------------------------------------------------------------------------
# Keeping the hosts in sync. Push from here first; --ff-only never merges.
# --------------------------------------------------------------------------

pull:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && git pull --ff-only"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && git pull --ff-only"

# Build or update each host's .venv from uv.lock; run it after a pull that
# changed pyproject.toml or uv.lock. uv sync removes whatever it was not asked
# for, which is why the GPU host's extras always come from GPU_EXTRAS.
# --locked: the hosts never rewrite uv.lock (that would leave the checkout
# dirty and break the next pull). A stale lock fails here instead; run
# `uv lock` on this machine and push.
sync:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(UV) sync --locked $(GPU_EXTRAS)"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && $(UV) sync --locked"

check:
	@echo "== local"
	@git log -1 --format='%h %s' && git status --short
	@echo "== $(GPU_HOST)"
	@$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && git log -1 --format='%h %s' && git status --short && $(UV) --version"
	@echo "== $(CAPTURE_HOST)"
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && git log -1 --format='%h %s' && git status --short && $(UV) --version"
	@$(SSH) $(CAPTURE_HOST) "ssh -O check $(GPU_HOST) 2>&1 || echo 'no connection to $(GPU_HOST): run make auth'"

# --------------------------------------------------------------------------
# A session
# --------------------------------------------------------------------------

# CAPTURE_HOST keeps one ssh connection to GPU_HOST open (ControlPersist) and
# every session reuses it. If it has lapsed, Duo opens a login window here
# over X11: log in, then close the window so this command can return.
auth:
	$(SSH) $(CAPTURE_HOST) "ssh -o LogLevel=ERROR $(GPU_HOST) true && ssh -O check $(GPU_HOST)"

# Prerequisites run left to right: start first, then wait.
run: start wait

# Every session writes into one folder, the same on the capture host and here:
#   results/<SESSION>_run/      make run / start / wait
#   results/<SESSION>_sensor/   make sensor-test
#   results/<SESSION>_work/     make work_capture
# Fixed file names inside (trace.csv, workload.log, ...), so tools take a folder.
RUN_DIR    = results/$(SESSION)_run
SENSOR_DIR = results/$(SESSION)_sensor
WORK_DIR   = results/$(SESSION)_work

# GPU_HOST, GPU_DIR and WORKLOAD go to run_session.sh as environment
# variables; it has no defaults of its own. Only the ( ... & ) part runs in
# the background, so a wrong CAPTURE_DIR or a script not pulled yet fails
# here, instead of leaving `make wait` waiting for a session that never began.
start:
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && test -f scripts/run_session.sh || \
		{ echo 'no scripts/run_session.sh in $(CAPTURE_DIR) on $(CAPTURE_HOST) -- make pull?' >&2; exit 1; }; \
		mkdir -p $(RUN_DIR) && \
		(GPU_HOST=$(GPU_HOST) GPU_DIR='$(GPU_DIR)' WORKLOAD='$(WORKLOAD)' \
		nohup bash scripts/run_session.sh $(SESSION)_run > $(RUN_DIR)/session.log 2>&1 < /dev/null &)"
	@echo "-- session $(SESSION) started on $(CAPTURE_HOST) in $(RUN_DIR); $(GPU_HOST) runs: $(WORKLOAD)"

# Ctrl-C only stops the waiting. The session keeps running on the capture
# host; pick it up again with `make wait SESSION=<id>`. Fails unless DONE is 0,
# so a failed workload shows up as a failed make.
wait:
	@$(SSH) $(CAPTURE_HOST) "test -d $(CAPTURE_DIR)/$(RUN_DIR)" || { echo "no $(RUN_DIR) on $(CAPTURE_HOST); use make wait SESSION=<id>"; exit 2; }
	@echo "-- waiting for $(SESSION) to finish"
	@until $(SSH) $(CAPTURE_HOST) "test -f $(CAPTURE_DIR)/$(RUN_DIR)/DONE"; do sleep 5; done
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR)/$(RUN_DIR) && echo '== events.log' && cat events.log && echo '== workload.log' && cat workload.log && grep -qx 0 DONE"

status:
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && tail -n +1 results/*/events.log | tail -n 20"

# --------------------------------------------------------------------------
# Sensor test: does the clamp see a load we switch on and off?
#
#   1. Write config.txt (this run's settings) into SENSOR_DIR here.
#   2. CAPTURE_HOST records CAPTURE_S seconds into SENSOR_DIR, in the background.
#   3. GPU_HOST runs burst.py with BURST_ARGS; its output, with the UNIX time of
#      every burst, is saved here as workload.log. That file is what labels
#      the trace.
#   4. Once capture.log says CSV:, put config.txt and workload.log next to
#      the trace on the capture host, plot (bursts shaded) and fold there, and
#      copy the whole folder back here.
#
#   SENSOR_DIR/  config.txt  trace.csv  trace.meta.json  capture.log
#                workload.log  plot.png  fold.png
#
# A real signal shows a much larger peak-to-peak on the drive period than on
# the control period.
# --------------------------------------------------------------------------

sensor-test:
	mkdir -p $(SENSOR_DIR)
	printf '%s\n' "session      $(SESSION)" "gpu_host     $(GPU_HOST)" "capture_host $(CAPTURE_HOST)" \
		"capture_s    $(CAPTURE_S)" "capture_args $(CAPTURE_ARGS)" \
		"burst_args   $(BURST_ARGS)" "burst_period $(BURST_PERIOD)" > $(SENSOR_DIR)/config.txt
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && mkdir -p $(SENSOR_DIR) && (nohup $(UV) run --no-sync python scripts/power_capture.py --output $(SENSOR_DIR)/trace.csv --duration-seconds $(CAPTURE_S) $(CAPTURE_ARGS) > $(SENSOR_DIR)/capture.log 2>&1 < /dev/null &)"
	@echo "-- capture armed for $(CAPTURE_S) s; starting the load in 5 s"
	sleep 5
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(UV) run --no-sync python scripts/burst.py $(BURST_ARGS)" 2>&1 | tee $(SENSOR_DIR)/workload.log
	@echo "-- load done; waiting for the capture to finish"
	@until $(SSH) $(CAPTURE_HOST) "grep -q '^CSV:' $(CAPTURE_DIR)/$(SENSOR_DIR)/capture.log"; do sleep 5; done
	scp -q -o LogLevel=ERROR $(SENSOR_DIR)/config.txt $(SENSOR_DIR)/workload.log "$(CAPTURE_HOST):$(CAPTURE_DIR)/$(SENSOR_DIR)/"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && cat $(SENSOR_DIR)/capture.log && $(UV) run --no-sync python scripts/plot_trace.py $(SENSOR_DIR) && $(UV) run --no-sync python scripts/fold_trace.py $(SENSOR_DIR) --period $(BURST_PERIOD)"
	scp -q -o LogLevel=ERROR "$(CAPTURE_HOST):$(CAPTURE_DIR)/$(SENSOR_DIR)/*" $(SENSOR_DIR)/
	@echo "-- done: $(SENSOR_DIR)"; ls -1 $(SENSOR_DIR)

# --------------------------------------------------------------------------
# Any workload, captured:  make work_capture CMD='uv run python scripts/x.py --args'
#
# Same flow as sensor-test, with CMD in place of burst.py. CMD runs on GPU_HOST
# from GPU_DIR with ~/.local/bin on PATH, so a plain `uv` works there (prefer
# `uv run --no-sync`: a session should not change the environment).
#
# The capture is a fixed CAPTURE_S window started 5 s before CMD, so CAPTURE_S
# must cover torch start-up plus the whole run. workload.log brackets CMD with
# "<unix> workload start" and "<unix> workload end exit=N" from GPU_HOST's own
# clock; plot.png draws both, and plot_trace.py warns when the window was too
# short. A failing CMD does not stop the target: the capture is still saved.
#
#   WORK_DIR/  config.txt  trace.csv  trace.meta.json  capture.log
#              workload.log  plot.png
# --------------------------------------------------------------------------

work_capture:
	@test -n "$(CMD)" || { echo "usage: make work_capture CMD='uv run python scripts/x.py --args' [CAPTURE_S=120]"; exit 2; }
	mkdir -p $(WORK_DIR)
	printf '%s\n' "session      $(SESSION)" "gpu_host     $(GPU_HOST)" "capture_host $(CAPTURE_HOST)" \
		"capture_s    $(CAPTURE_S)" "capture_args $(CAPTURE_ARGS)" "cmd          $(CMD)" > $(WORK_DIR)/config.txt
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && mkdir -p $(WORK_DIR) && (nohup $(UV) run --no-sync python scripts/power_capture.py --output $(WORK_DIR)/trace.csv --duration-seconds $(CAPTURE_S) $(CAPTURE_ARGS) > $(WORK_DIR)/capture.log 2>&1 < /dev/null &)"
	@echo "-- capture armed for $(CAPTURE_S) s; starting CMD on $(GPU_HOST) in 5 s"
	sleep 5
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(GPU_ENV)export PATH=$(dir $(UV)):\$$PATH && echo \$$(date +%s.%N) workload start host=\$$(hostname) && ( $(CMD) ); rc=\$$?; echo \$$(date +%s.%N) workload end exit=\$$rc" 2>&1 | tee $(WORK_DIR)/workload.log
	@echo "-- CMD done; waiting for the capture to finish"
	@until $(SSH) $(CAPTURE_HOST) "grep -q '^CSV:' $(CAPTURE_DIR)/$(WORK_DIR)/capture.log"; do sleep 5; done
	@j=$$(sed -n 's/^[0-9.]* pair config //p' $(WORK_DIR)/workload.log | head -n 1); \
		if [ -n "$$j" ]; then echo "$$j" > $(WORK_DIR)/pair.json; \
		sed -n 's/^[0-9.]* pair \(gpu[01] .*\)$$/\1/p' $(WORK_DIR)/workload.log >> $(WORK_DIR)/config.txt; fi
	scp -q -o LogLevel=ERROR $(WORK_DIR)/config.txt $(WORK_DIR)/workload.log $$(ls $(WORK_DIR)/pair.json 2> /dev/null) "$(CAPTURE_HOST):$(CAPTURE_DIR)/$(WORK_DIR)/"
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && cat $(WORK_DIR)/capture.log && $(UV) run --no-sync python scripts/plot_trace.py $(WORK_DIR)"
	scp -q -o LogLevel=ERROR "$(CAPTURE_HOST):$(CAPTURE_DIR)/$(WORK_DIR)/*" $(WORK_DIR)/
	@echo "-- done: $(WORK_DIR)"; ls -1 $(WORK_DIR)

# --------------------------------------------------------------------------
# Before any capture: models on disk, and where each one runs out of memory.
#
# Both jobs run for a long time, so they are started detached on GPU_HOST and
# survive this ssh session; follow them with `make gpu-tail`. Neither uses the
# scope. Gated models (Llama, Gemma, Mistral) need, once per account, the
# license accepted on huggingface.co and `uv run hf auth login` on GPU_HOST.
#
#   results/<SESSION>_download/download.log    on GPU_HOST
#   results/preflight/$(PREFLIGHT_TAG).jsonl   on GPU_HOST, one probe per line,
#   results/preflight/<SESSION>.log            resumed by the next make preflight
# --------------------------------------------------------------------------

download-list:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(GPU_ENV)$(UV) run --no-sync python scripts/download_models.py $(MODELS) --dry-run"

download-check:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(GPU_ENV)$(UV) run --no-sync python scripts/download_models.py $(MODELS) --check"

download:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(GPU_ENV)mkdir -p results/$(SESSION)_download && \
		(nohup $(UV) run --no-sync python scripts/download_models.py $(MODELS) \
		> results/$(SESSION)_download/download.log 2>&1 < /dev/null &)"
	@echo "-- downloading $(MODELS) on $(GPU_HOST): results/$(SESSION)_download/download.log (make gpu-tail)"

preflight:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(GPU_ENV)mkdir -p results/preflight && \
		(nohup $(UV) run --no-sync python scripts/preflight.py $(PREFLIGHT_ARGS) \
		--mem-gib $(PREFLIGHT_MEM_GIB) --out results/preflight/$(PREFLIGHT_TAG).jsonl \
		> results/preflight/$(SESSION).log 2>&1 < /dev/null &)"
	@echo "-- preflight on $(GPU_HOST), budget $(PREFLIGHT_MEM_GIB) GiB: results/preflight/$(SESSION).log"
	@echo "   follow: make gpu-tail    stop: make gpu-stop"

preflight-report:
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(UV) run --no-sync python scripts/preflight.py --report results/preflight/$(PREFLIGHT_TAG).jsonl"

preflight-fetch:
	mkdir -p results
	scp -q -r -o LogLevel=ERROR "$(GPU_HOST):$(GPU_DIR)/results/preflight" results/
	@echo "-- results/preflight/"; ls -1 results/preflight

# The newest download or preflight log, and whether either is still running.
gpu-tail:
	@$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && f=\$$(ls -t results/*_download/download.log results/preflight/*.log 2>/dev/null | head -1) && \
		echo == \$$f && tail -n 30 \$$f; echo == running; pgrep -u \$$(id -u) -af 'scripts/[d]ownload_models.py|scripts/[p]reflight.py|scripts/[w]orkload.py|scripts/[p]air.py|scripts/[b]urst.py' || echo none"

# Stop every download, preflight, workload or burst this account runs on
# GPU_HOST: when another user needs the GPUs, or a run misbehaves. Preflight
# resumes where it stopped. The [x] in each pattern keeps pkill from matching
# the very command line that carries it.
gpu-stop:
	@$(SSH) $(GPU_HOST) "pkill -u \$$(id -u) -f 'scripts/[d]ownload_models.py|scripts/[p]reflight.py|scripts/[w]orkload.py|scripts/[p]air.py|scripts/[b]urst.py' && echo stopped || echo 'nothing was running'; \
		sleep 2; pgrep -u \$$(id -u) -af 'scripts/[d]ownload_models.py|scripts/[p]reflight.py|scripts/[w]orkload.py|scripts/[p]air.py|scripts/[b]urst.py' || echo 'none left'"

# --------------------------------------------------------------------------
# Unattended sweep: the capture host runs every cell of the manifests itself
# (scripts/sweep.sh), so this machine can sleep or disconnect once it starts.
#
#   make auth                                     once: capture host -> GPU host
#   make sweep MANIFEST='manifests/bridge_train.txt manifests/bridge_bert_inference.txt'
#   make sweep-status                             progress, from anywhere
#   make sweep-stop                               end after the current cell
#   make sweep-fetch                              copy every result folder here
#
# Each cell lands in results/<UTC>_work/ on the capture host exactly as with
# make work_capture; results/<SESSION>_sweep/sweep.log has one line per cell.
# The sweep waits while anyone else has a process on the GPU host, ends if the
# ssh connection to it lapses (Duo would block a new one), and ends after three
# failed captures in a row.
# --------------------------------------------------------------------------

SWEEP_DIR = results/$(SESSION)_sweep

sweep:
	@test -n "$(MANIFEST)" || { echo "usage: make sweep MANIFEST='manifests/x.txt ...'"; exit 2; }
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && test -f scripts/sweep.sh && ls $(MANIFEST) > /dev/null || \
		{ echo 'scripts/sweep.sh or a manifest is missing on $(CAPTURE_HOST) -- make pull?' >&2; exit 1; }; \
		ssh -O check $(GPU_HOST) 2> /dev/null || { echo 'no open ssh connection to $(GPU_HOST) -- run make auth' >&2; exit 1; }; \
		mkdir -p $(SWEEP_DIR) && \
		(GPU_HOST=$(GPU_HOST) GPU_DIR='$(GPU_DIR)' UV='$(UV)' CAPTURE_S=$(CAPTURE_S) \
		CAPTURE_ARGS='$(CAPTURE_ARGS)' GPU_ENV='$(GPU_ENV)' \
		nohup bash scripts/sweep.sh $(SESSION) $(MANIFEST) > $(SWEEP_DIR)/nohup.log 2>&1 < /dev/null &)"
	@echo "-- sweep $(SESSION) started on $(CAPTURE_HOST); this machine can sleep now"
	@echo "   progress: make sweep-status    stop: make sweep-stop    copy here: make sweep-fetch"

sweep-status:
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && d=\$$(ls -td results/*_sweep 2> /dev/null | head -n 1) && \
		echo == \$$d && tail -n 12 \$$d/sweep.log; \
		pgrep -u \$$(id -u) -f 'scripts/[s]weep.sh' > /dev/null && echo == running || echo == not running"

sweep-stop:
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && d=\$$(ls -td results/*_sweep 2> /dev/null | head -n 1) && \
		touch \$$d/STOP && echo stop requested for \$$d: it ends after the current cell"
	@echo "   to cut the current cell short as well: make gpu-stop"

# Folders already here are left alone.
sweep-fetch:
	mkdir -p results
	rsync -a --ignore-existing -e "ssh -o LogLevel=ERROR" "$(CAPTURE_HOST):$(patsubst ~/%,%,$(CAPTURE_DIR))/results/" results/
	@echo "-- results/ now has $$(ls -d results/*_work 2> /dev/null | wc -l | tr -d ' ') work folders"

# --------------------------------------------------------------------------
# Two workloads at once, one per GPU (the mixed-signal test): the clamp reads
# both cards, so the trace is their sum. scripts/pair.py starts both, plays the
# signature with both GPUs idle, and measures PAIR_S seconds with both running.
#
#   make pair GPU0='--model gpt2 --mode training --batch 8 --seq 256 --precision fp16 --mem-gib 90' \
#             GPU1='--model qwen2.5_0.5b --mode inference --batch 64 --seq 128 --precision fp16 \
#                   --new-tokens 64 --prefill-logits all --inputs prompt --mem-gib 90' [CAPTURE_S=170]
#   make pair GPU0=idle GPU1='...'          one GPU busy, the other idle
#
# GPU0/GPU1 are workload.py arguments without --gpu (and without single
# quotes). What ran with what is written three ways into the cell's folder:
# config.txt (gpu0 / gpu1 lines), pair.json (full config and label), and
# workload.log (both workloads' own logs, nvidia-smi during the measurement).
# A whole manifest of pair cells: make sweep MANIFEST=manifests/pair_mixed.txt
# --------------------------------------------------------------------------

PAIR_S ?= 60

pair:
	@test -n "$(GPU0)" -a -n "$(GPU1)" || { echo "usage: make pair GPU0='<workload.py args>|idle' GPU1='<workload.py args>|idle' [CAPTURE_S=170]"; exit 2; }
	$(MAKE) work_capture SESSION=$(SESSION) CAPTURE_S=$(CAPTURE_S) \
		CMD="uv run --no-sync python scripts/pair.py --seconds $(PAIR_S) --gpu0 '$(GPU0)' --gpu1 '$(GPU1)'"
