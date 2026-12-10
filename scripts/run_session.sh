#!/usr/bin/env bash
# One session. Runs on the CAPTURE host (ut-linux), started detached by
# `make start`, so it carries on if the Mac sleeps or disconnects.
#
#   bash scripts/run_session.sh <session-id>
#
# Everything goes to results/<session-id>/:
#   events.log    start and end, each line led by a UNIX timestamp
#   workload.log  whatever the GPU-host command printed
#   DONE          the workload's exit code. Written last, whatever happens,
#                 so `make wait` always has something to stop on.
#
# The GPU host is reached through the ssh connection `make auth` keeps open.
# Without it this refuses to start: a fresh connection would sit waiting for a
# Duo login in a browser window nobody is looking at.

set -u

SESSION=${1:?usage: run_session.sh <session-id>}
GPU_HOST=${GPU_HOST:-ut-rtx}
GPU_DIR=${GPU_DIR:-'~/work/gpu_power_h100'}    # literal ~, expanded on the GPU host
WORKLOAD=${WORKLOAD:-python3 scripts/dummy_workload.py --seconds 60}

OUT=results/$SESSION
mkdir -p "$OUT"

log() {
    local now
    now=$(date +%s.%N)
    echo "$now $(date -u -d "@$now" +%FT%T.%3NZ) $*" >> "$OUT/events.log"
}

rc=255    # ssh's own code for "could not connect"; replaced once the workload runs
trap 'log "end exit=$rc"; echo "$rc" > "$OUT/DONE"' EXIT

if ! ssh -O check "$GPU_HOST" 2>/dev/null; then
    log "error: no open ssh connection to $GPU_HOST -- run 'make auth' first"
    exit 1
fi

log "start gpu_host=$GPU_HOST workload=$WORKLOAD"
ssh -n -o BatchMode=yes -o LogLevel=ERROR "$GPU_HOST" "cd $GPU_DIR && $WORKLOAD" \
    > "$OUT/workload.log" 2>&1
rc=$?
