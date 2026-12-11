#!/usr/bin/env bash
# One session. Runs on the capture host, started detached by `make start`, so
# it carries on if the machine that started it sleeps or disconnects.
#
# Nothing in here names a host or a path. The Makefile passes all of it, so
# moving to another machine is an edit to the Makefile alone:
#
#   GPU_HOST=<alias> GPU_DIR=<dir> WORKLOAD=<command> \
#       bash scripts/run_session.sh <session-id>
#
#   GPU_HOST   ssh alias of the GPU host as THIS host's ~/.ssh/config knows it,
#              with ControlMaster set so `make auth` can keep a connection open
#   GPU_DIR    repo checkout on the GPU host; a leading ~ is expanded there
#   WORKLOAD   command the GPU host runs from GPU_DIR
#
# Everything goes to results/<session-id>/:
#   events.log    start and end, each line led by a UNIX timestamp
#   workload.log  whatever WORKLOAD printed
#   DONE          WORKLOAD's exit code. Written last, whatever happens, so
#                 `make wait` always has something to stop on.
#
# Refuses to start without an open ssh connection to GPU_HOST: a fresh one
# would sit waiting for a Duo login in a browser nobody is looking at.

set -u

SESSION=${1:?usage: GPU_HOST=.. GPU_DIR=.. WORKLOAD=.. run_session.sh <session-id>}
OUT=results/$SESSION
mkdir -p "$OUT"

log() {
    local now
    now=$(date +%s.%N)
    echo "$now $(date -u -d "@$now" +%FT%T.%3NZ) $*" >> "$OUT/events.log"
}

rc=255    # ssh's own code for "could not connect"; replaced once WORKLOAD runs
trap 'log "end exit=$rc"; echo "$rc" > "$OUT/DONE"' EXIT

for var in GPU_HOST GPU_DIR WORKLOAD; do
    if [ -z "${!var:-}" ]; then
        log "error: $var is not set -- start sessions with make start"
        exit 2
    fi
done

if ! ssh -O check "$GPU_HOST" 2>/dev/null; then
    log "error: no open ssh connection to $GPU_HOST -- run make auth first"
    exit 1
fi

log "start gpu_host=$GPU_HOST gpu_dir=$GPU_DIR workload=$WORKLOAD"
ssh -n -o BatchMode=yes -o LogLevel=ERROR "$GPU_HOST" "cd $GPU_DIR && $WORKLOAD" \
    > "$OUT/workload.log" 2>&1
rc=$?
