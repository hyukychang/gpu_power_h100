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
# with macOS.

# ==========================================================================
# EDIT HERE. Hosts, paths and the workload live only in this block; the
# scripts get them from here. Any of them can also be set for a single run:
#
#     make run GPU_HOST=ut-h100
# ==========================================================================

# ssh aliases. GPU_HOST must exist in the ~/.ssh/config of BOTH this machine
# and CAPTURE_HOST, because the capture host connects to it on its own. On the
# capture host that entry also needs ControlMaster/ControlPersist, so that
# `make auth` can leave a connection open for the sessions to reuse.
GPU_HOST     = ut-rtx
CAPTURE_HOST = ut-linux

# Repo checkout on each host. Leave a leading ~ as it is: each host expands it
# to its own home.
GPU_DIR      = ~/work/gpu_power_h100
CAPTURE_DIR  = ~/work/gpu_power_h100

# uv, by full path: a command sent over ssh never reaches the line in
# ~/.bashrc that puts ~/.local/bin on PATH. This is where the installer puts it.
UV           = ~/.local/bin/uv

# What `make sync` installs on GPU_HOST on top of the base dependencies.
# Empty for now; --extra gpu once a workload needs torch.
GPU_EXTRAS   =

# What GPU_HOST runs during a session, from GPU_DIR. --no-sync means a session
# never changes the environment, only `make sync` does; without a .venv, uv
# makes an empty one and anything beyond the standard library fails to import.
WORKLOAD     = $(UV) run --no-sync python scripts/dummy_workload.py --seconds 60

# Quoting: CMD travels inside "..." so it may not contain " or $. WORKLOAD and
# GPU_DIR travel inside '...' within that, so they may not contain ' either.

# ==========================================================================

# LogLevel=ERROR hides the login banner each connection would print.
SSH = ssh -o LogLevel=ERROR

# A fresh id per make invocation, so `make run` uses one id for start and wait.
SESSION := $(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: hello mkdir-tmp rm-tmp gpu capture pull sync check auth run start wait status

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
	$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && $(CMD)"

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

# GPU_HOST, GPU_DIR and WORKLOAD go to run_session.sh as environment
# variables; it has no defaults of its own. Only the ( ... & ) part runs in
# the background, so a wrong CAPTURE_DIR or a script not pulled yet fails
# here, instead of leaving `make wait` waiting for a session that never began.
start:
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && test -f scripts/run_session.sh || \
		{ echo 'no scripts/run_session.sh in $(CAPTURE_DIR) on $(CAPTURE_HOST) -- make pull?' >&2; exit 1; }; \
		mkdir -p results/$(SESSION) && \
		(GPU_HOST=$(GPU_HOST) GPU_DIR='$(GPU_DIR)' WORKLOAD='$(WORKLOAD)' \
		nohup bash scripts/run_session.sh $(SESSION) > results/$(SESSION)/session.log 2>&1 < /dev/null &)"
	@echo "-- session $(SESSION) started on $(CAPTURE_HOST); $(GPU_HOST) runs: $(WORKLOAD)"

# Ctrl-C only stops the waiting. The session keeps running on the capture
# host; pick it up again with `make wait SESSION=<id>`. Fails unless DONE is 0,
# so a failed workload shows up as a failed make.
wait:
	@$(SSH) $(CAPTURE_HOST) "test -d $(CAPTURE_DIR)/results/$(SESSION)" || { echo "no session $(SESSION) on $(CAPTURE_HOST); use make wait SESSION=<id>"; exit 2; }
	@echo "-- waiting for $(SESSION) to finish"
	@until $(SSH) $(CAPTURE_HOST) "test -f $(CAPTURE_DIR)/results/$(SESSION)/DONE"; do sleep 5; done
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR)/results/$(SESSION) && echo '== events.log' && cat events.log && echo '== workload.log' && cat workload.log && grep -qx 0 DONE"

status:
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && tail -n +1 results/*/events.log | tail -n 20"
