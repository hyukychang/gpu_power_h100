"""Capture an HSTS016L current waveform with a PicoScope 2408B.

The public ``measure_function_power`` helper starts a block capture, optionally
runs a Python callable, and writes the measured waveform to CSV.  The callable
is deliberately generic so GPU workloads can be connected later without
coupling this module to PyTorch or a particular model.

The HSTS016L-100A commonly outputs 2.5 V at zero current and changes by
0.625 V at 100 A (6.25 mV/A).  Check the label or datasheet for the exact
sensor variant: some versions use a different output span.  For accurate
absolute current, measure the real zero-current output and pass it as
``zero_current_voltage_v``.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

try:
    from .picosdk_runtime import configure_macos_picosdk_path
except ImportError:  # Support: python pico_control/power_capture.py
    from picosdk_runtime import configure_macos_picosdk_path


T = TypeVar("T")

DEFAULT_SAMPLING_FREQUENCY_HZ = 100_000.0
DEFAULT_SENSOR_SENSITIVITY_V_PER_A = 0.00625
DEFAULT_ZERO_CURRENT_VOLTAGE_V = 2.5
MAX_CAPTURE_SAMPLES = 10_000_000

_CHANNEL_NAMES = {name: f"PS2000A_CHANNEL_{name}" for name in "ABCD"}
_RANGE_NAMES = {
    "20MV": "PS2000A_20MV",
    "50MV": "PS2000A_50MV",
    "100MV": "PS2000A_100MV",
    "200MV": "PS2000A_200MV",
    "500MV": "PS2000A_500MV",
    "1V": "PS2000A_1V",
    "2V": "PS2000A_2V",
    "5V": "PS2000A_5V",
    "10V": "PS2000A_10V",
    "20V": "PS2000A_20V",
}
_RANGE_VOLTS = {
    "20MV": 0.020,
    "50MV": 0.050,
    "100MV": 0.100,
    "200MV": 0.200,
    "500MV": 0.500,
    "1V": 1.0,
    "2V": 2.0,
    "5V": 5.0,
    "10V": 10.0,
    "20V": 20.0,
}
_OFFSET_LIMIT_VOLTS = {
    "20MV": 0.25,
    "50MV": 0.25,
    "100MV": 0.25,
    "200MV": 0.25,
    "500MV": 2.5,
    "1V": 2.5,
    "2V": 2.5,
    "5V": 25.0,
    "10V": 25.0,
    "20V": 25.0,
}


@dataclass(frozen=True)
class PowerCaptureResult(Generic[T]):
    """Paths, timing, and the callable's return value for one capture."""

    csv_path: Path
    metadata_path: Path
    requested_sampling_frequency_hz: float
    actual_sampling_frequency_hz: float
    sample_count: int
    capture_window_seconds: float
    input_overflow: bool
    function_start_seconds: float | None
    function_end_seconds: float | None
    function_fully_captured: bool | None
    function_return_value: T | None


def _load_driver() -> tuple[Any, Callable[[int], None]]:
    """Load the native driver only when a real capture is requested."""

    configure_macos_picosdk_path()
    try:
        from picosdk.functions import assert_pico_ok
        from picosdk.ps2000a import ps2000a
    except ImportError as exc:
        raise RuntimeError(
            "picosdk is unavailable. From the repository root, run "
            "`uv sync --extra pico` first."
        ) from exc
    return ps2000a, assert_pico_ok


def _normalize_range(input_range: str) -> str:
    key = input_range.strip().upper().replace("±", "").replace(" ", "")
    if key not in _RANGE_NAMES:
        choices = ", ".join(_RANGE_NAMES)
        raise ValueError(f"input_range must be one of: {choices}")
    return key


def _validate_parameters(
    *,
    sampling_frequency_hz: float,
    capture_duration_seconds: float,
    sensor_sensitivity_v_per_a: float,
    zero_current_voltage_v: float,
    analog_offset_v: float,
    supply_voltage_v: float,
    current_direction: int,
    primary_turns: int,
    lead_in_seconds: float,
    channel: str,
) -> str:
    for name, value in (
        ("sampling_frequency_hz", sampling_frequency_hz),
        ("capture_duration_seconds", capture_duration_seconds),
        ("sensor_sensitivity_v_per_a", sensor_sensitivity_v_per_a),
        ("supply_voltage_v", supply_voltage_v),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")
    if not math.isfinite(zero_current_voltage_v):
        raise ValueError("zero_current_voltage_v must be finite")
    if not math.isfinite(analog_offset_v):
        raise ValueError("analog_offset_v must be finite")
    if current_direction not in {-1, 1}:
        raise ValueError("current_direction must be +1 or -1")
    if isinstance(primary_turns, bool) or not isinstance(primary_turns, int):
        raise ValueError("primary_turns must be a positive integer")
    if primary_turns <= 0:
        raise ValueError("primary_turns must be a positive integer")
    if lead_in_seconds < 0 or lead_in_seconds >= capture_duration_seconds:
        raise ValueError(
            "lead_in_seconds must be non-negative and shorter than the capture"
        )
    normalized_channel = channel.strip().upper()
    if normalized_channel not in _CHANNEL_NAMES:
        raise ValueError("channel must be A, B, C, or D")
    return normalized_channel


def _prepare_output_paths(output_csv: str | Path, overwrite: bool) -> tuple[Path, Path]:
    csv_path = Path(output_csv).expanduser().resolve()
    if csv_path.suffix.lower() != ".csv":
        raise ValueError("output_csv must end in .csv")
    metadata_path = csv_path.with_suffix(".meta.json")
    if not overwrite:
        existing = [path for path in (csv_path, metadata_path) if path.exists()]
        if existing:
            names = ", ".join(str(path) for path in existing)
            raise FileExistsError(f"Refusing to overwrite existing output: {names}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    return csv_path, metadata_path


def _query_timebase(
    ps: Any,
    assert_pico_ok: Callable[[int], None],
    handle: ctypes.c_int16,
    timebase: int,
    sample_count: int,
) -> tuple[float, int] | None:
    interval_ns = ctypes.c_float()
    max_samples = ctypes.c_int32()
    status = ps.ps2000aGetTimebase2(
        handle,
        timebase,
        sample_count,
        ctypes.byref(interval_ns),
        0,
        ctypes.byref(max_samples),
        0,
    )
    if status == ps.PICO_STATUS["PICO_INVALID_TIMEBASE"]:
        return None
    assert_pico_ok(status)
    if max_samples.value < sample_count:
        raise ValueError(
            f"The scope can store only {max_samples.value:,} samples with the "
            f"selected settings, but {sample_count:,} were requested. Reduce "
            "the sampling frequency or capture duration."
        )
    return float(interval_ns.value), int(max_samples.value)


def _select_timebase(
    ps: Any,
    assert_pico_ok: Callable[[int], None],
    handle: ctypes.c_int16,
    requested_frequency_hz: float,
    estimated_sample_count: int,
) -> tuple[int, float]:
    """Choose the fastest supported timebase that does not exceed the request."""

    target_interval_ns = 1e9 / requested_frequency_hz

    first_valid: tuple[int, float] | None = None
    for timebase in range(65):
        answer = _query_timebase(
            ps, assert_pico_ok, handle, timebase, estimated_sample_count
        )
        if answer is not None:
            first_valid = (timebase, answer[0])
            break
    if first_valid is None:
        raise RuntimeError("The PicoScope reported no valid timebase")

    lower_timebase, lower_interval_ns = first_valid
    if lower_interval_ns >= target_interval_ns:
        return lower_timebase, lower_interval_ns

    upper_timebase = max(lower_timebase + 1, 2)
    while True:
        answer = _query_timebase(
            ps, assert_pico_ok, handle, upper_timebase, estimated_sample_count
        )
        if answer is not None and answer[0] >= target_interval_ns:
            upper_interval_ns = answer[0]
            break
        if answer is not None:
            lower_timebase, lower_interval_ns = upper_timebase, answer[0]
        if upper_timebase >= 2**31:
            raise RuntimeError("Could not find a sufficiently slow PicoScope timebase")
        upper_timebase = min(upper_timebase * 2, 2**31)

    while upper_timebase - lower_timebase > 1:
        middle = (lower_timebase + upper_timebase) // 2
        answer = _query_timebase(
            ps, assert_pico_ok, handle, middle, estimated_sample_count
        )
        if answer is None:
            lower_timebase = middle
        elif answer[0] < target_interval_ns:
            lower_timebase, lower_interval_ns = middle, answer[0]
        else:
            upper_timebase, upper_interval_ns = middle, answer[0]

    return upper_timebase, upper_interval_ns


def _write_capture_files(
    *,
    csv_path: Path,
    metadata_path: Path,
    adc_values: Sequence[int],
    max_adc: int,
    input_range_key: str,
    analog_offset_v: float,
    actual_interval_seconds: float,
    capture_start_unix_seconds: float,
    zero_current_voltage_v: float,
    sensor_sensitivity_v_per_a: float,
    supply_voltage_v: float,
    current_direction: int,
    primary_turns: int,
    function_start_seconds: float | None,
    function_end_seconds: float | None,
    metadata: Mapping[str, Any],
    overwrite: bool,
) -> None:
    mode = "w" if overwrite else "x"
    positive_range_v = _RANGE_VOLTS[input_range_key]
    with csv_path.open(mode, newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "sample_index",
                "time_s",
                "unix_time_s_estimated",
                "phase",
                "adc_count",
                "sensor_voltage_v",
                "current_a",
                "supply_voltage_v",
                "power_w",
            )
        )
        for index, adc_count in enumerate(adc_values):
            sample_time = index * actual_interval_seconds
            digitized_voltage = (adc_count / max_adc) * positive_range_v
            sensor_voltage = digitized_voltage - analog_offset_v
            current = (
                current_direction
                * (sensor_voltage - zero_current_voltage_v)
                / (sensor_sensitivity_v_per_a * primary_turns)
            )
            if function_start_seconds is None:
                phase = "capture"
            elif sample_time < function_start_seconds:
                phase = "before_function"
            elif function_end_seconds is None or sample_time <= function_end_seconds:
                phase = "function"
            else:
                phase = "after_function"
            writer.writerow(
                (
                    index,
                    f"{sample_time:.12g}",
                    f"{capture_start_unix_seconds + sample_time:.12f}",
                    phase,
                    adc_count,
                    f"{sensor_voltage:.12g}",
                    f"{current:.12g}",
                    f"{supply_voltage_v:.12g}",
                    f"{current * supply_voltage_v:.12g}",
                )
            )

    with metadata_path.open(mode, encoding="utf-8") as output:
        json.dump(metadata, output, indent=2, sort_keys=True)
        output.write("\n")


def measure_function_power(
    function: Callable[..., T] | None,
    *,
    output_csv: str | Path,
    sampling_frequency_hz: float = DEFAULT_SAMPLING_FREQUENCY_HZ,
    capture_duration_seconds: float,
    function_args: Sequence[Any] = (),
    function_kwargs: Mapping[str, Any] | None = None,
    lead_in_seconds: float = 0.25,
    channel: str = "A",
    input_range: str = "1V",
    analog_offset_v: float = -2.5,
    zero_current_voltage_v: float = DEFAULT_ZERO_CURRENT_VOLTAGE_V,
    sensor_sensitivity_v_per_a: float = DEFAULT_SENSOR_SENSITIVITY_V_PER_A,
    supply_voltage_v: float = 12.0,
    current_direction: int = 1,
    primary_turns: int = 1,
    overwrite: bool = False,
) -> PowerCaptureResult[T]:
    """Measure current/power while optionally running ``function``.

    ``capture_duration_seconds`` is the total fixed block-capture window.  The
    function starts after ``lead_in_seconds`` and should finish before the
    window ends.  If it runs longer, the CSV is still written but
    ``function_fully_captured`` is false.

    Power is calculated as measured current times ``supply_voltage_v``.  This
    assumes a fixed rail voltage (for example, 12 V PCIe or a non-PD 5 V USB
    supply).  It is not a simultaneous voltage measurement.

    ``primary_turns`` is normally 1.  If one isolated low-voltage conductor is
    looped through the clamp several times to amplify a small current, pass the
    actual number of turns so the reported current is divided back correctly.

    The default -2.5 V analog offset centers the sensor's nominal 2.5 V output
    inside the narrower +/-1 V input range, improving effective resolution.
    """

    normalized_channel = _validate_parameters(
        sampling_frequency_hz=sampling_frequency_hz,
        capture_duration_seconds=capture_duration_seconds,
        sensor_sensitivity_v_per_a=sensor_sensitivity_v_per_a,
        zero_current_voltage_v=zero_current_voltage_v,
        analog_offset_v=analog_offset_v,
        supply_voltage_v=supply_voltage_v,
        current_direction=current_direction,
        primary_turns=primary_turns,
        lead_in_seconds=lead_in_seconds,
        channel=channel,
    )
    input_range_key = _normalize_range(input_range)
    offset_limit = _OFFSET_LIMIT_VOLTS[input_range_key]
    if abs(analog_offset_v) > offset_limit:
        raise ValueError(
            f"analog_offset_v must be within +/-{offset_limit:g} V for the "
            f"{input_range_key} range on the PicoScope 2408B"
        )
    csv_path, metadata_path = _prepare_output_paths(output_csv, overwrite)

    estimated_sample_count = math.ceil(
        sampling_frequency_hz * capture_duration_seconds
    )
    if estimated_sample_count > MAX_CAPTURE_SAMPLES:
        raise ValueError(
            f"Capture would request {estimated_sample_count:,} samples; the "
            f"safety limit is {MAX_CAPTURE_SAMPLES:,}. Reduce frequency or duration."
        )

    ps, assert_pico_ok = _load_driver()
    handle = ctypes.c_int16()
    scope_open = False
    capture_started = False
    function_return_value: T | None = None
    function_error: Exception | None = None

    try:
        assert_pico_ok(ps.ps2000aOpenUnit(ctypes.byref(handle), None))
        scope_open = True

        channel_enum = ps.PS2000A_CHANNEL[_CHANNEL_NAMES[normalized_channel]]
        range_enum = ps.PS2000A_RANGE[_RANGE_NAMES[input_range_key]]
        assert_pico_ok(
            ps.ps2000aSetChannel(
                handle,
                channel_enum,
                1,
                ps.PS2000A_COUPLING["PS2000A_DC"],
                range_enum,
                analog_offset_v,
            )
        )
        for unused_channel in "ABCD":
            if unused_channel == normalized_channel:
                continue
            assert_pico_ok(
                ps.ps2000aSetChannel(
                    handle,
                    ps.PS2000A_CHANNEL[_CHANNEL_NAMES[unused_channel]],
                    0,
                    ps.PS2000A_COUPLING["PS2000A_DC"],
                    range_enum,
                    0.0,
                )
            )

        timebase, actual_interval_ns = _select_timebase(
            ps,
            assert_pico_ok,
            handle,
            sampling_frequency_hz,
            estimated_sample_count,
        )
        actual_interval_seconds = actual_interval_ns * 1e-9
        sample_count = math.ceil(capture_duration_seconds / actual_interval_seconds)
        if sample_count > MAX_CAPTURE_SAMPLES:
            raise ValueError(
                f"The selected timebase requires {sample_count:,} samples; "
                f"the safety limit is {MAX_CAPTURE_SAMPLES:,}."
            )
        _query_timebase(ps, assert_pico_ok, handle, timebase, sample_count)

        adc_buffer = (ctypes.c_int16 * sample_count)()
        assert_pico_ok(
            ps.ps2000aSetDataBuffer(
                handle,
                channel_enum,
                ctypes.byref(adc_buffer),
                sample_count,
                0,
                ps.PS2000A_RATIO_MODE["PS2000A_RATIO_MODE_NONE"],
            )
        )

        time_indisposed_ms = ctypes.c_int32()
        run_block_call_start = time.monotonic()
        assert_pico_ok(
            ps.ps2000aRunBlock(
                handle,
                0,
                sample_count,
                timebase,
                0,
                ctypes.byref(time_indisposed_ms),
                0,
                None,
                None,
            )
        )
        run_block_setup_seconds = time.monotonic() - run_block_call_start
        # On the 2408B, RunBlock can spend a measurable amount of time setting
        # up the acquisition before it returns.  Sample zero corresponds much
        # more closely to this point than to the time immediately before the
        # call.  Starting the host clock here avoids shifting short GPU pulses
        # by the USB/driver setup latency (about 0.17 s in the pilot captures).
        capture_start_unix_seconds = time.time()
        capture_start_monotonic = time.monotonic()
        capture_started = True

        function_start_seconds: float | None = None
        function_end_seconds: float | None = None
        if function is not None:
            time.sleep(lead_in_seconds)
            function_start_seconds = time.monotonic() - capture_start_monotonic
            try:
                function_return_value = function(
                    *tuple(function_args), **dict(function_kwargs or {})
                )
            except Exception as exc:  # Save the trace before propagating it.
                function_error = exc
            finally:
                function_end_seconds = time.monotonic() - capture_start_monotonic

        ready = ctypes.c_int16(0)
        wait_deadline = time.monotonic() + max(10.0, capture_duration_seconds * 2)
        while not ready.value:
            assert_pico_ok(ps.ps2000aIsReady(handle, ctypes.byref(ready)))
            if time.monotonic() > wait_deadline:
                raise TimeoutError("Timed out while waiting for PicoScope block capture")
            if not ready.value:
                time.sleep(min(0.01, max(actual_interval_seconds, 0.001)))

        returned_samples = ctypes.c_uint32(sample_count)
        overflow = ctypes.c_int16()
        assert_pico_ok(
            ps.ps2000aGetValues(
                handle,
                0,
                ctypes.byref(returned_samples),
                1,
                ps.PS2000A_RATIO_MODE["PS2000A_RATIO_MODE_NONE"],
                0,
                ctypes.byref(overflow),
            )
        )
        sample_count = int(returned_samples.value)

        maximum_adc = ctypes.c_int16()
        assert_pico_ok(ps.ps2000aMaximumValue(handle, ctypes.byref(maximum_adc)))
        if maximum_adc.value <= 0:
            raise RuntimeError("PicoScope returned an invalid maximum ADC value")

        capture_window_seconds = sample_count * actual_interval_seconds
        function_fully_captured = (
            None
            if function_end_seconds is None
            else function_end_seconds <= capture_window_seconds
        )
        input_overflow = bool(overflow.value & (1 << channel_enum))
        metadata = {
            "capture_started_utc": datetime.fromtimestamp(
                capture_start_unix_seconds, tz=timezone.utc
            ).isoformat(),
            "requested_sampling_frequency_hz": sampling_frequency_hz,
            "actual_sampling_frequency_hz": 1.0 / actual_interval_seconds,
            "actual_sample_interval_seconds": actual_interval_seconds,
            "sample_count": sample_count,
            "capture_window_seconds": capture_window_seconds,
            "timebase": timebase,
            "driver_estimated_capture_ms": time_indisposed_ms.value,
            "run_block_setup_seconds": run_block_setup_seconds,
            "channel": normalized_channel,
            "coupling": "DC",
            "input_range": input_range_key,
            "analog_offset_v": analog_offset_v,
            "maximum_adc_count": maximum_adc.value,
            "input_overflow": input_overflow,
            "zero_current_voltage_v": zero_current_voltage_v,
            "sensor_sensitivity_v_per_a": sensor_sensitivity_v_per_a,
            "supply_voltage_v": supply_voltage_v,
            "current_direction": current_direction,
            "primary_turns": primary_turns,
            "function_name": getattr(function, "__qualname__", None),
            "function_start_seconds": function_start_seconds,
            "function_end_seconds": function_end_seconds,
            "function_fully_captured": function_fully_captured,
            "function_error": repr(function_error) if function_error else None,
            "phase_timestamps_are_approximate": True,
        }
        _write_capture_files(
            csv_path=csv_path,
            metadata_path=metadata_path,
            adc_values=adc_buffer[:sample_count],
            max_adc=maximum_adc.value,
            input_range_key=input_range_key,
            analog_offset_v=analog_offset_v,
            actual_interval_seconds=actual_interval_seconds,
            capture_start_unix_seconds=capture_start_unix_seconds,
            zero_current_voltage_v=zero_current_voltage_v,
            sensor_sensitivity_v_per_a=sensor_sensitivity_v_per_a,
            supply_voltage_v=supply_voltage_v,
            current_direction=current_direction,
            primary_turns=primary_turns,
            function_start_seconds=function_start_seconds,
            function_end_seconds=function_end_seconds,
            metadata=metadata,
            overwrite=overwrite,
        )

        result = PowerCaptureResult(
            csv_path=csv_path,
            metadata_path=metadata_path,
            requested_sampling_frequency_hz=sampling_frequency_hz,
            actual_sampling_frequency_hz=1.0 / actual_interval_seconds,
            sample_count=sample_count,
            capture_window_seconds=capture_window_seconds,
            input_overflow=input_overflow,
            function_start_seconds=function_start_seconds,
            function_end_seconds=function_end_seconds,
            function_fully_captured=function_fully_captured,
            function_return_value=function_return_value,
        )
        if function_fully_captured is False:
            warnings.warn(
                "The function ran beyond the PicoScope capture window. Increase "
                "capture_duration_seconds for the next run.",
                RuntimeWarning,
                stacklevel=2,
            )
        if function_error is not None:
            raise function_error
        return result
    finally:
        if scope_open:
            if capture_started:
                ps.ps2000aStop(handle)
            ps.ps2000aCloseUnit(handle)


def capture_power_to_csv(
    *,
    output_csv: str | Path,
    sampling_frequency_hz: float = DEFAULT_SAMPLING_FREQUENCY_HZ,
    capture_duration_seconds: float,
    **measurement_options: Any,
) -> PowerCaptureResult[None]:
    """Capture for a fixed duration without running a Python callable."""

    measurement_options.setdefault("lead_in_seconds", 0.0)
    return measure_function_power(
        None,
        output_csv=output_csv,
        sampling_frequency_hz=sampling_frequency_hz,
        capture_duration_seconds=capture_duration_seconds,
        **measurement_options,
    )


def _build_parser() -> argparse.ArgumentParser:
    # Every scope and sensor setting is required on the command line. The old
    # defaults (100 kHz, 1 V range, 5 V supply) belonged to the RTX rig and once
    # produced a 424-million-sample capture; the Makefile passes all of these
    # from config.mk, so a missing one should fail here rather than be guessed.
    parser = argparse.ArgumentParser(
        description="Capture an HSTS016L waveform with a PicoScope 2408B."
    )
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--sampling-frequency-hz", type=float, required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--channel", choices=tuple("ABCD"), required=True)
    parser.add_argument("--input-range", choices=tuple(_RANGE_NAMES), required=True)
    parser.add_argument("--analog-offset-v", type=float, required=True)
    parser.add_argument("--zero-current-voltage-v", type=float, required=True)
    parser.add_argument("--sensor-sensitivity-v-per-a", type=float, required=True)
    parser.add_argument("--supply-voltage-v", type=float, required=True)
    parser.add_argument("--current-direction", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--primary-turns", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = capture_power_to_csv(
        output_csv=args.output,
        sampling_frequency_hz=args.sampling_frequency_hz,
        capture_duration_seconds=args.duration_seconds,
        channel=args.channel,
        input_range=args.input_range,
        analog_offset_v=args.analog_offset_v,
        zero_current_voltage_v=args.zero_current_voltage_v,
        sensor_sensitivity_v_per_a=args.sensor_sensitivity_v_per_a,
        supply_voltage_v=args.supply_voltage_v,
        current_direction=args.current_direction,
        primary_turns=args.primary_turns,
        overwrite=args.overwrite,
    )
    print(f"CSV: {result.csv_path}")
    print(f"Metadata: {result.metadata_path}")
    print(f"Actual sampling frequency: {result.actual_sampling_frequency_hz:.6g} Hz")
    print(f"Samples: {result.sample_count:,}")
    if result.input_overflow:
        print("Warning: Channel input overflow occurred; use a wider input range.")


if __name__ == "__main__":
    main()
