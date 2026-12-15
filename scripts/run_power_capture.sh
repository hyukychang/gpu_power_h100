#!/usr/bin/env bash

set -eu

# Override any setting by exporting it before running this script.
# Example: CAPTURE_S=90 OUTPUT=results/test/trace.csv bash scripts/run_power_capture.sh
UV="${UV:-$HOME/.local/bin/uv}"
CAPTURE_S="${CAPTURE_S:-160}"
SAMPLE_HZ="${SAMPLE_HZ:-1000}"
SCOPE_CHANNEL="${SCOPE_CHANNEL:-A}"
INPUT_RANGE="${INPUT_RANGE:-500MV}"
ANALOG_OFFSET_V="${ANALOG_OFFSET_V:--2.1}"
ZERO_CURRENT_V="${ZERO_CURRENT_V:-2.5}"
SENSITIVITY_V_PER_A="${SENSITIVITY_V_PER_A:-0.00625}"
SUPPLY_V="${SUPPLY_V:-12}"
CURRENT_DIRECTION="${CURRENT_DIRECTION:--1}"
PRIMARY_TURNS="${PRIMARY_TURNS:-1}"
SESSION="${SESSION:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT="${OUTPUT:-results/${SESSION}_capture/trace.csv}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
mkdir -p "$(dirname "$OUTPUT")"

"$UV" run --no-sync python scripts/power_capture.py \
    --output "$OUTPUT" \
    --duration-seconds "$CAPTURE_S" \
    --sampling-frequency-hz "$SAMPLE_HZ" \
    --channel "$SCOPE_CHANNEL" \
    --input-range "$INPUT_RANGE" \
    --analog-offset-v "$ANALOG_OFFSET_V" \
    --zero-current-voltage-v "$ZERO_CURRENT_V" \
    --sensor-sensitivity-v-per-a "$SENSITIVITY_V_PER_A" \
    --supply-voltage-v "$SUPPLY_V" \
    --current-direction "$CURRENT_DIRECTION" \
    --primary-turns "$PRIMARY_TURNS"
