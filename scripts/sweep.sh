#!/usr/bin/env bash
# Unattended capture of many cells. Runs ON THE CAPTURE HOST, started detached
# by `make sweep`, so the machine that started it can sleep or disconnect.
#
#   GPU_HOST=.. GPU_DIR=.. UV=.. CAPTURE_S=.. CAPTURE_ARGS=.. [GPU_ENV=..] \
#       bash scripts/sweep.sh <sweep-id> <manifest> [<manifest> ...]
#
# A manifest has one GPU-host command per line, run from GPU_DIR (blank lines
# and lines starting with # are skipped). A line may begin with capture_s=N to
# set the capture window for that cell; otherwise CAPTURE_S applies.
#
# Every cell is what `make work_capture` does, done locally:
#   results/<UTC>_work/  config.txt trace.csv trace.meta.json capture.log
#                        workload.log plot.png
# plus one line per cell in results/<sweep-id>_sweep/sweep.log.
#
# Checked before every cell:
#   STOP          results/<sweep-id>_sweep/STOP (make sweep-stop) ends the sweep
#   ssh           the ControlMaster connection to GPU_HOST (make auth) must be
#                 open: a fresh login would wait on Duo, so the sweep ends instead
#   other users   any compute process on GPU_HOST means someone else is
#                 working: wait and re-check, never measure on top of them
#   scope         three captures failing in a row end the sweep (scope gone,
#                 PicoScope 7 holding it, ...)

set -u

SWEEP=${1:?usage: sweep.sh <sweep-id> <manifest> [<manifest> ...]}
shift
[ $# -ge 1 ] || { echo "error: no manifest given"; exit 2; }
for v in GPU_HOST GPU_DIR UV CAPTURE_S CAPTURE_ARGS; do
    [ -n "${!v:-}" ] || { echo "error: $v is not set -- start sweeps with make sweep"; exit 2; }
done
GPU_ENV=${GPU_ENV:-}
BUSY_WAIT_S=${BUSY_WAIT_S:-60}

# Keep the capture host from suspending for the whole sweep, if this account
# is allowed to (a desktop session's idle suspend ignores ssh work).
if [ -z "${SWEEP_INHIBITED:-}" ] && command -v systemd-inhibit > /dev/null \
    && systemd-inhibit --what=sleep:idle --who=gpu_power_h100 --why=check true 2> /dev/null; then
    export SWEEP_INHIBITED=1
    exec systemd-inhibit --what=sleep:idle --who=gpu_power_h100 \
        --why="power-trace sweep $SWEEP" bash "$0" "$SWEEP" "$@"
fi

LUV=${UV/#\~/$HOME}          # uv here; UV itself keeps ~ for the GPU host
RBIN=$(dirname "$UV")        # still ~/..., expanded by the GPU host's shell
OUT=results/${SWEEP}_sweep
LOG=$OUT/sweep.log
mkdir -p "$OUT"
SSH="ssh -n -o BatchMode=yes -o LogLevel=ERROR"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

# A scripts/pair.py cell (one workload per GPU at once): what ran on which GPU,
# next to the trace -- pair.json (the full config and label) and one gpu0/gpu1
# line each in config.txt.
pair_record() {
    local d=$1 j
    j=$(sed -n 's/^[0-9.]* pair config //p' "$d/workload.log" | head -n 1)
    [ -n "$j" ] || return 0
    echo "$j" > "$d/pair.json"
    sed -n 's/^[0-9.]* pair \(gpu[01] .*\)$/\1/p' "$d/workload.log" >> "$d/config.txt"
}

# Compute processes on GPU_HOST right now; between cells none of them are ours.
others_on_gpus() {
    $SSH "$GPU_HOST" "nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c ." 2> /dev/null
}

cells=$(cat "$@" | grep -c -v -E '^[[:space:]]*(#|$)')
say "start sweep $SWEEP: $cells cells from $*  gpu_host=$GPU_HOST default capture_s=$CAPTURE_S"
n=0 ok=0 failed=0 capfail=0

while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in '' | \#* | [[:space:]]*\#*) continue ;; esac
    [[ $line =~ ^[[:space:]]*$ ]] && continue
    next=$((n + 1))

    if [ -f "$OUT/STOP" ]; then say "STOP file: ending before cell $next"; break; fi
    if ! ssh -O check "$GPU_HOST" 2> /dev/null; then
        say "no open ssh connection to $GPU_HOST (run make auth); ending before cell $next"
        break
    fi
    while :; do
        busy=$(others_on_gpus)
        [ "$busy" = "0" ] && break
        [ -f "$OUT/STOP" ] && break
        say "GPU host busy (${busy:-unknown} compute processes); waiting ${BUSY_WAIT_S} s"
        sleep "$BUSY_WAIT_S"
    done
    if [ -f "$OUT/STOP" ]; then say "STOP file: ending before cell $next"; break; fi
    n=$next

    cap=$CAPTURE_S cmd=$line
    if [[ $line =~ ^[[:space:]]*capture_s=([0-9]+)[[:space:]]+(.*)$ ]]; then
        cap=${BASH_REMATCH[1]} cmd=${BASH_REMATCH[2]}
    fi
    id=$(date -u +%Y%m%dT%H%M%SZ)
    dir=results/${id}_work
    mkdir -p "$dir"
    printf '%s\n' "session      $id" "sweep        $SWEEP cell $n/$cells" \
        "gpu_host     $GPU_HOST" "capture_host $(hostname)" "capture_s    $cap" \
        "capture_args $CAPTURE_ARGS" "cmd          $cmd" > "$dir/config.txt"

    # shellcheck disable=SC2086  # CAPTURE_ARGS is a list of flags
    "$LUV" run --no-sync python scripts/power_capture.py --output "$dir/trace.csv" \
        --duration-seconds "$cap" $CAPTURE_ARGS > "$dir/capture.log" 2>&1 < /dev/null &
    cap_pid=$!
    sleep 5
    $SSH "$GPU_HOST" "cd $GPU_DIR && ${GPU_ENV}export PATH=$RBIN:\$PATH && \
echo \$(date +%s.%N) workload start host=\$(hostname) && ( $cmd ); rc=\$?; \
echo \$(date +%s.%N) workload end exit=\$rc" > "$dir/workload.log" 2>&1
    wait "$cap_pid"
    cap_rc=$?
    pair_record "$dir"

    wrc=$(sed -n 's/.* workload end exit=\([0-9]*\).*/\1/p' "$dir/workload.log" | tail -n 1)
    note=""
    if [ "$cap_rc" -eq 0 ] && [ -f "$dir/trace.csv" ]; then
        capfail=0
        "$LUV" run --no-sync python scripts/plot_trace.py "$dir" > "$dir/plot.log" 2>&1 < /dev/null
        note=$(grep -h WARNING "$dir/plot.log" | head -n 1)
    else
        capfail=$((capfail + 1))
        note="CAPTURE FAILED: $(tail -n 1 "$dir/capture.log")"
    fi
    if [ "${wrc:-x}" = "0" ] && [ "$cap_rc" -eq 0 ]; then ok=$((ok + 1)); else failed=$((failed + 1)); fi
    say "cell $n/$cells $id workload_exit=${wrc:-none} capture_exit=$cap_rc ${note:+[$note] }:: $cmd"

    if [ "$capfail" -ge 3 ]; then say "3 captures failed in a row; ending (scope?)"; break; fi
done < <(cat "$@")

say "end sweep $SWEEP: ok=$ok failed=$failed of $n attempted ($cells listed)"
touch "$OUT/DONE"
