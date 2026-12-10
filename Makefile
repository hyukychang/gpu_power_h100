# Drive the two hosts from this machine.
#
#   make pull                 git pull on both hosts
#   make check                git HEAD here and on both hosts, and whether
#                             ut-linux's connection to the GPU host is open
#   make auth                 open that connection (a Duo login may pop up here)
#   make run                  one test session: start, then wait for it to end
#   make start                start a session on ut-linux; returns at once
#   make wait SESSION=<id>    block until that session is DONE, then show it
#   make status               latest events of every session on ut-linux
#
#   make                      hostname and pwd on both hosts
#   make mkdir-tmp / rm-tmp   create / remove tmp/ on both hosts
#   make gpu     CMD='ls -la' run anything on the GPU host
#   make capture CMD='ls -la' run anything on the capture host
#
# Who runs what in a session:
#
#   this machine  `make start` sends one ssh to ut-linux and is done. It can
#                 sleep or disconnect from then on.
#   ut-linux      scripts/run_session.sh: logs start, runs the workload on the
#                 GPU host over ssh, logs end, writes DONE.
#   ut-rtx        scripts/dummy_workload.py, about 60 s.
#
# Every recipe is plain ssh, so this runs with the GNU Make 3.81 that ships
# with macOS. CMD sits inside double quotes, so it must not contain `"` or `$`.

GPU_HOST     = ut-rtx
CAPTURE_HOST = ut-linux

GPU_DIR      = ~/work/gpu_power_h100
CAPTURE_DIR  = ~/work/gpu_power_h100

# LogLevel=ERROR hides the UT login banner each connection would print.
SSH = ssh -o LogLevel=ERROR

# A fresh id per make invocation, so `make run` uses one id for start and wait.
SESSION := $(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: hello mkdir-tmp rm-tmp gpu capture pull check auth run start wait status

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

check:
	@echo "== local"
	@git log -1 --format='%h %s' && git status --short
	@echo "== $(GPU_HOST)"
	@$(SSH) $(GPU_HOST) "cd $(GPU_DIR) && git log -1 --format='%h %s' && git status --short"
	@echo "== $(CAPTURE_HOST)"
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && git log -1 --format='%h %s' && git status --short"
	@$(SSH) $(CAPTURE_HOST) "ssh -O check $(GPU_HOST) 2>&1 || echo 'no connection to $(GPU_HOST): run make auth'"

# --------------------------------------------------------------------------
# A session
# --------------------------------------------------------------------------

# ut-linux keeps one ssh connection to the GPU host open (ControlPersist 8h)
# and every session reuses it. If it has lapsed, Duo opens a login window here
# over X11: log in, then close the window so this command can return.
auth:
	$(SSH) $(CAPTURE_HOST) "ssh -o LogLevel=ERROR $(GPU_HOST) true && ssh -O check $(GPU_HOST)"

# Prerequisites run left to right: start first, then wait.
run: start wait

start:
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && mkdir -p results/$(SESSION) && GPU_HOST=$(GPU_HOST) nohup bash scripts/run_session.sh $(SESSION) > results/$(SESSION)/session.log 2>&1 < /dev/null &"
	@echo "-- session $(SESSION) started on $(CAPTURE_HOST)"

# Ctrl-C only stops the waiting. The session keeps running on ut-linux; pick it
# up again with `make wait SESSION=<id>`.
wait:
	@$(SSH) $(CAPTURE_HOST) "test -d $(CAPTURE_DIR)/results/$(SESSION)" || { echo "no session $(SESSION) on $(CAPTURE_HOST); use make wait SESSION=<id>"; exit 2; }
	@echo "-- waiting for $(SESSION) to finish"
	@until $(SSH) $(CAPTURE_HOST) "test -f $(CAPTURE_DIR)/results/$(SESSION)/DONE"; do sleep 5; done
	@$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR)/results/$(SESSION) && echo '== events.log' && cat events.log && echo '== workload.log' && cat workload.log"

status:
	$(SSH) $(CAPTURE_HOST) "cd $(CAPTURE_DIR) && tail -n +1 results/*/events.log | tail -n 20"
