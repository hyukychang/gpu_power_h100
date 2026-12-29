"""Per-window power-trace features, copied verbatim from the RTX 3090 project.

Source: gpu_power_consumption/scripts/windowed_power_analysis.py (feature sets
and extract_window_features with its helpers). Kept identical so the H100
numbers use the same 131 features, and the same 55-feature `enhanced` set the
RTX QDA used. Do not edit the feature code here without changing it there.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

DEFAULT_WINDOW_SECONDS = 2.0
DEFAULT_BOUNDARY_GUARD_SECONDS = 0.5
DEFAULT_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (1.0, 5.0),
    (5.0, 20.0),
    (20.0, 50.0),
    (50.0, 100.0),
    (100.0, 250.0),
    (250.0, 500.0),
)

# The original feature set is kept as a named baseline so that new signal
# descriptors can be evaluated without silently moving the goalposts.
BASELINE_CLASSIFIER_FEATURES: tuple[str, ...] = (
    "mean_above_idle_w",
    "median_above_idle_w",
    "std_w",
    "p95_p05_w",
    "mad_w",
    "diff_rms_w",
    "total_variation_per_s",
    "zero_crossing_rate",
    "high_fraction",
    "low_fraction",
    "high_bursts_per_s",
    "low_dips_per_s",
    "autocorr_peak_value",
    "autocorr_peak_frequency_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
    "psd_1_20_fraction",
    "psd_20_100_fraction",
    "psd_100_250_fraction",
    "psd_low_high_ratio",
)

# These features emphasize waveform shape rather than absolute load.  Ratios,
# multiscale differences, and temporal-complexity statistics are useful when a
# new batch/sequence setting changes mean power but preserves the workload's
# switching pattern.
SHAPE_CLASSIFIER_FEATURES: tuple[str, ...] = (
    "load_normalized_std",
    "load_normalized_p95_p05",
    "diff_rms_to_std",
    "second_diff_rms_to_diff_rms",
    "turning_point_rate",
    "permutation_entropy_order3",
    "hjorth_mobility",
    "hjorth_complexity",
    "segment_mean_std_to_std",
    "segment_mean_range_to_std",
    "segment_std_cv",
    "segment_energy_cv",
    "lag_diff_rms_norm_4ms",
    "lag_diff_rms_norm_16ms",
    "lag_diff_rms_norm_64ms",
    "lag_diff_rms_norm_128ms",
    "allan_deviation_norm_8ms",
    "allan_deviation_norm_32ms",
    "allan_deviation_norm_128ms",
    "autocorr_5ms",
    "autocorr_10ms",
    "autocorr_50ms",
    "autocorr_100ms",
    "autocorr_abs_area_100ms",
    "autocorr_abs_area_500ms",
    "autocorr_peak_prominence",
    "spectral_rolloff_50_hz",
    "spectral_rolloff_85_hz",
    "spectral_rolloff_95_hz",
    "spectral_peak_fraction",
    "spectral_top5_fraction",
    "spectral_crest",
    "spectral_frequency_kurtosis",
    "spectral_flatness",
    "psd_1_20_fraction",
    "psd_20_100_fraction",
    "psd_100_250_fraction",
    "psd_low_high_ratio",
)

# Phase-two descriptors capture information that the coarse FFT bands and
# first-order differences do not retain: localized changes across time scales,
# short autoregressive structure, and the detailed shape of the log spectrum.
MULTISCALE_CLASSIFIER_FEATURES: tuple[str, ...] = (
    "haar_energy_fraction_2ms",
    "haar_energy_fraction_4ms",
    "haar_energy_fraction_8ms",
    "haar_energy_fraction_16ms",
    "haar_energy_fraction_32ms",
    "haar_energy_fraction_64ms",
    "haar_energy_fraction_128ms",
    "ar_prediction_error_ratio_order6",
    "ar_coefficient_1",
    "ar_coefficient_2",
    "ar_coefficient_3",
    "ar_coefficient_4",
    "ar_coefficient_5",
    "ar_coefficient_6",
    "log_spectral_slope",
    "log_spectral_dct_1",
    "log_spectral_dct_2",
    "log_spectral_dct_3",
    "log_spectral_dct_4",
    "log_spectral_dct_5",
    "log_spectral_dct_6",
)

# The balanced set combines a small number of physically interpretable load
# features with the load-invariant shape descriptors above.  It intentionally
# omits many near-duplicate raw amplitude statistics to make covariance-based
# classifiers more stable on held-out parameter combinations.
ENHANCED_CLASSIFIER_FEATURES: tuple[str, ...] = (
    "mean_above_idle_w",
    "median_above_idle_w",
    "std_w",
    "p95_p05_w",
    "near_idle_fraction_10w",
    "low_load_fraction_50w",
    "tail_asymmetry",
    "interdecile_iqr_ratio",
    "high_bursts_per_s",
    "low_dips_per_s",
    "high_burst_mean_ms",
    "low_dip_mean_ms",
    "autocorr_peak_value",
    "autocorr_peak_frequency_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
    *SHAPE_CLASSIFIER_FEATURES,
)

# The selected-v2 pool is deliberately broader than the final model.  Each
# outer validation fold ranks and correlation-prunes this pool using only its
# training runs, then keeps at most SELECTED_FEATURE_COUNT features.
SELECTED_V2_BASE_FEATURES: tuple[str, ...] = tuple(
    dict.fromkeys((*ENHANCED_CLASSIFIER_FEATURES, *MULTISCALE_CLASSIFIER_FEATURES))
)
SELECTED_FEATURE_COUNT = 16
SELECTED_MAX_ABSOLUTE_SPEARMAN = 0.90
QDA_SHRINKAGE_CANDIDATES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)

RUN_VARIABILITY_SOURCE_FEATURES: tuple[str, ...] = (
    "mean_above_idle_w",
    "std_w",
    "p95_p05_w",
    "near_idle_fraction_10w",
    "turning_point_rate",
    "permutation_entropy_order3",
    "autocorr_peak_value",
    "spectral_entropy",
    "psd_20_100_fraction",
    "psd_100_250_fraction",
    "haar_energy_fraction_8ms",
    "haar_energy_fraction_32ms",
    "ar_prediction_error_ratio_order6",
)

# The iteration period separates all eight classes on its own inside a fixed
# (batch, sequence) cell, but no feature captured it: autocorr_peak_frequency_hz
# correlates with the true period at -0.04 because its peak lands on switching
# ripple. cycle_normalize.py writes these two columns, and callers drop the ones
# a given table lacks, so older analysis directories are unaffected.
PERIOD_CLASSIFIER_FEATURES: tuple[str, ...] = (
    "period_samples",
    "log_period_samples",
)

CLASSIFIER_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "baseline": BASELINE_CLASSIFIER_FEATURES,
    "shape_only": SHAPE_CLASSIFIER_FEATURES,
    "enhanced": ENHANCED_CLASSIFIER_FEATURES,
    "enhanced_period": ENHANCED_CLASSIFIER_FEATURES + PERIOD_CLASSIFIER_FEATURES,
}

# Backward-compatible alias used by parameter summaries and external imports.
DEFAULT_CLASSIFIER_FEATURES = ENHANCED_CLASSIFIER_FEATURES


def _window_start_indices(
    available_samples: int,
    window_samples: int,
    stride_samples: int,
) -> list[int]:
    if window_samples > available_samples:
        return []
    return list(range(0, available_samples - window_samples + 1, stride_samples))




def _median_absolute_deviation(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)))


def _count_true_runs(mask: np.ndarray) -> tuple[int, int]:
    lengths = _true_run_lengths(mask)
    if lengths.size == 0:
        return 0, 0
    return int(len(lengths)), int(np.max(lengths))


def _true_run_lengths(mask: np.ndarray) -> np.ndarray:
    """Return lengths of consecutive true regions in samples."""

    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not np.any(mask):
        return np.asarray([], dtype=np.int64)
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return ends - starts


def _smooth(values: np.ndarray, sample_count: int) -> np.ndarray:
    if sample_count <= 1:
        return values
    sample_count = min(sample_count, len(values))
    kernel = np.full(sample_count, 1.0 / sample_count)
    return np.convolve(values, kernel, mode="same")


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(abs(denominator), np.finfo(float).eps))


def _permutation_entropy_order3(values: np.ndarray) -> float:
    """Normalized ordinal-pattern entropy using consecutive triples."""

    if len(values) < 3:
        return 0.0
    triples = np.lib.stride_tricks.sliding_window_view(values, 3)
    patterns = np.argsort(triples, axis=1, kind="stable")
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    probabilities = counts.astype(np.float64) / float(np.sum(counts))
    entropy = -float(np.sum(probabilities * np.log2(probabilities)))
    return entropy / math.log2(6.0)


def _multiscale_haar_features(
    values: np.ndarray,
    sampling_hz: float,
) -> dict[str, float]:
    """Return scale-normalized Haar-like detail energy.

    Adjacent block means form a simple Haar detail coefficient.  Dividing its
    energy by the signal variance removes most dependence on absolute load.
    """

    values = np.asarray(values, dtype=np.float64)
    variance = float(np.var(values))
    result: dict[str, float] = {}
    for scale_ms in (2, 4, 8, 16, 32, 64, 128):
        half_block = max(1, round(scale_ms * sampling_hz / 1_000.0))
        full_block = 2 * half_block
        block_count = len(values) // full_block
        if block_count < 1 or variance <= np.finfo(float).eps:
            energy_fraction = 0.0
        else:
            blocks = values[: block_count * full_block].reshape(
                block_count, full_block
            )
            details = blocks[:, :half_block].mean(axis=1) - blocks[
                :, half_block:
            ].mean(axis=1)
            energy_fraction = float(np.mean(details**2) / (2.0 * variance))
        result[f"haar_energy_fraction_{scale_ms}ms"] = energy_fraction
    return result


def _autoregressive_features(
    values: np.ndarray,
    *,
    order: int = 6,
) -> dict[str, float]:
    """Fit a small Yule-Walker AR model to normalized samples."""

    values = np.asarray(values, dtype=np.float64)
    centered = values - float(np.mean(values))
    scale = float(np.std(centered))
    result = {f"ar_coefficient_{lag}": 0.0 for lag in range(1, order + 1)}
    result[f"ar_prediction_error_ratio_order{order}"] = 0.0
    if len(values) <= order or scale <= np.finfo(float).eps:
        return result

    normalized = centered / scale
    autocovariance = np.asarray(
        [
            float(np.dot(normalized[lag:], normalized[: len(normalized) - lag]))
            / len(normalized)
            for lag in range(order + 1)
        ]
    )
    toeplitz = np.asarray(
        [
            [autocovariance[abs(row - column)] for column in range(order)]
            for row in range(order)
        ]
    )
    ridge = max(1e-6, 1e-4 * float(np.trace(toeplitz)) / order)
    coefficients = np.linalg.solve(
        toeplitz + ridge * np.eye(order), autocovariance[1 : order + 1]
    )
    lagged = np.column_stack(
        [normalized[order - lag : len(normalized) - lag] for lag in range(1, order + 1)]
    )
    residual = normalized[order:] - lagged @ coefficients
    for lag, coefficient in enumerate(coefficients, start=1):
        result[f"ar_coefficient_{lag}"] = float(coefficient)
    result[f"ar_prediction_error_ratio_order{order}"] = float(np.mean(residual**2))
    return result


def _temporal_shape_features(
    values: np.ndarray,
    sampling_hz: float,
) -> dict[str, float]:
    """Describe dynamics after normalizing away absolute power scale."""

    values = np.asarray(values, dtype=np.float64)
    centered = values - float(np.mean(values))
    d1 = np.diff(values)
    d2 = np.diff(d1)
    std = float(np.std(centered))
    d1_rms = float(np.sqrt(np.mean(d1**2))) if d1.size else 0.0
    d2_rms = float(np.sqrt(np.mean(d2**2))) if d2.size else 0.0
    turning_points = (
        int(np.count_nonzero(d1[:-1] * d1[1:] < 0.0)) if d1.size >= 2 else 0
    )

    mobility = math.sqrt(_safe_ratio(float(np.var(d1)), float(np.var(values))))
    derivative_mobility = math.sqrt(
        _safe_ratio(float(np.var(d2)), float(np.var(d1)))
    )

    segment_count = min(8, len(values))
    segments = [segment for segment in np.array_split(values, segment_count) if len(segment)]
    segment_means = np.asarray([np.mean(segment) for segment in segments])
    segment_stds = np.asarray([np.std(segment) for segment in segments])
    segment_energy = np.asarray(
        [np.mean((segment - float(np.mean(values))) ** 2) for segment in segments]
    )

    result: dict[str, float] = {
        "diff_rms_to_std": _safe_ratio(d1_rms, std),
        "second_diff_rms_to_diff_rms": _safe_ratio(d2_rms, d1_rms),
        "turning_point_rate": turning_points / max(len(d1) - 1, 1),
        "permutation_entropy_order3": _permutation_entropy_order3(values),
        "hjorth_mobility": mobility,
        "hjorth_complexity": _safe_ratio(derivative_mobility, mobility),
        "segment_mean_std_to_std": _safe_ratio(float(np.std(segment_means)), std),
        "segment_mean_range_to_std": _safe_ratio(float(np.ptp(segment_means)), std),
        "segment_std_cv": _safe_ratio(
            float(np.std(segment_stds)), float(np.mean(segment_stds))
        ),
        "segment_energy_cv": _safe_ratio(
            float(np.std(segment_energy)), float(np.mean(segment_energy))
        ),
    }

    for lag_ms in (2, 4, 8, 16, 32, 64, 128):
        lag = max(1, round(lag_ms * sampling_hz / 1_000.0))
        if lag >= len(values):
            normalized_rms = 0.0
        else:
            lag_diff = values[lag:] - values[:-lag]
            normalized_rms = _safe_ratio(
                float(np.sqrt(np.mean(lag_diff**2))), std
            )
        result[f"lag_diff_rms_norm_{lag_ms}ms"] = normalized_rms

    for block_ms in (8, 32, 128):
        block = max(1, round(block_ms * sampling_hz / 1_000.0))
        block_count = len(values) // block
        if block_count < 2:
            allan = 0.0
        else:
            means = values[: block_count * block].reshape(block_count, block).mean(axis=1)
            allan = math.sqrt(0.5 * float(np.mean(np.diff(means) ** 2)))
        result[f"allan_deviation_norm_{block_ms}ms"] = _safe_ratio(allan, std)
    result.update(_multiscale_haar_features(values, sampling_hz))
    result.update(_autoregressive_features(values))
    return result


def _autocorrelation_features(
    values: np.ndarray,
    sampling_hz: float,
) -> dict[str, float]:
    centered = values.astype(np.float64, copy=False) - float(np.mean(values))
    energy = float(np.dot(centered, centered))
    result: dict[str, float] = {}
    if energy <= np.finfo(float).eps:
        for lag_ms in (1, 5, 10, 50, 100):
            result[f"autocorr_{lag_ms}ms"] = 0.0
        result["autocorr_peak_value"] = 0.0
        result["autocorr_peak_lag_ms"] = 0.0
        result["autocorr_peak_frequency_hz"] = 0.0
        result["autocorr_abs_area_100ms"] = 0.0
        result["autocorr_abs_area_500ms"] = 0.0
        result["autocorr_peak_prominence"] = 0.0
        result["autocorr_first_zero_lag_ms"] = 0.0
        return result

    nfft = 1 << (2 * len(centered) - 1).bit_length()
    transformed = np.fft.rfft(centered, n=nfft)
    autocorr = np.fft.irfft(transformed * np.conjugate(transformed), n=nfft)
    autocorr = autocorr[: len(centered)] / energy

    for lag_ms in (1, 5, 10, 50, 100):
        lag = max(1, round(lag_ms * sampling_hz / 1_000.0))
        result[f"autocorr_{lag_ms}ms"] = (
            float(autocorr[lag]) if lag < len(autocorr) else math.nan
        )

    low_lag = max(2, round(0.002 * sampling_hz))
    high_lag = min(len(autocorr) - 1, round(0.5 * sampling_hz))
    if high_lag < low_lag:
        peak_lag = low_lag
        peak_value = 0.0
    else:
        region = autocorr[low_lag : high_lag + 1]
        local = np.flatnonzero(
            (region[1:-1] > region[:-2]) & (region[1:-1] >= region[2:])
        ) + 1
        if local.size:
            local_values = region[local]
            relative_index = int(local[int(np.argmax(local_values))])
        else:
            relative_index = int(np.argmax(region))
        peak_lag = low_lag + relative_index
        peak_value = float(autocorr[peak_lag])

    peak_lag_seconds = peak_lag / sampling_hz
    result["autocorr_peak_value"] = peak_value
    result["autocorr_peak_lag_ms"] = 1_000.0 * peak_lag_seconds
    result["autocorr_peak_frequency_hz"] = (
        1.0 / peak_lag_seconds if peak_lag_seconds > 0 else 0.0
    )
    for horizon_ms in (100, 500):
        horizon = min(
            len(autocorr) - 1,
            max(1, round(horizon_ms * sampling_hz / 1_000.0)),
        )
        result[f"autocorr_abs_area_{horizon_ms}ms"] = float(
            np.mean(np.abs(autocorr[1 : horizon + 1]))
        )
    comparison_region = autocorr[low_lag : high_lag + 1]
    result["autocorr_peak_prominence"] = max(
        0.0, peak_value - float(np.median(comparison_region))
    )
    zero_indices = np.flatnonzero(autocorr[1:] <= 0.0)
    first_zero_lag = int(zero_indices[0] + 1) if zero_indices.size else 0
    result["autocorr_first_zero_lag_ms"] = (
        first_zero_lag / sampling_hz * 1_000.0 if first_zero_lag else 0.0
    )
    return result


def _welch_psd(
    values: np.ndarray,
    sampling_hz: float,
    *,
    segment_samples: int = 1_024,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    segment_samples = min(segment_samples, len(values))
    if segment_samples < 4:
        raise ValueError("A spectral window requires at least four samples")
    step = max(1, segment_samples // 2)
    starts = _window_start_indices(len(values), segment_samples, step)
    if not starts:
        starts = [0]
    taper = np.hanning(segment_samples)
    scale = sampling_hz * float(np.sum(taper**2))
    spectra = []
    for start in starts:
        segment = values[start : start + segment_samples]
        segment = segment - float(np.mean(segment))
        psd = np.abs(np.fft.rfft(segment * taper)) ** 2 / scale
        if segment_samples % 2 == 0:
            psd[1:-1] *= 2.0
        else:
            psd[1:] *= 2.0
        spectra.append(psd)
    frequencies = np.fft.rfftfreq(segment_samples, d=1.0 / sampling_hz)
    return frequencies, np.mean(np.vstack(spectra), axis=0)


def _band_power(
    frequencies: np.ndarray,
    psd: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    nyquist = float(frequencies[-1])
    low_hz = max(0.0, low_hz)
    high_hz = min(high_hz, nyquist)
    include_high = math.isclose(high_hz, nyquist)
    if include_high:
        mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    else:
        mask = (frequencies >= low_hz) & (frequencies < high_hz)
    if np.count_nonzero(mask) < 2:
        return 0.0
    return float(np.trapezoid(psd[mask], frequencies[mask]))


def _log_spectral_shape_features(
    frequencies: np.ndarray,
    psd: np.ndarray,
    *,
    coefficient_count: int = 6,
) -> dict[str, float]:
    """Summarize fine log-spectrum shape with scale-invariant cosine terms."""

    result = {
        "log_spectral_slope": 0.0,
        **{
            f"log_spectral_dct_{index}": 0.0
            for index in range(1, coefficient_count + 1)
        },
    }
    valid = (frequencies >= 1.0) & np.isfinite(psd)
    f = frequencies[valid]
    p = psd[valid]
    if len(f) < 8 or float(np.max(p)) <= np.finfo(float).tiny:
        return result

    epsilon = np.finfo(float).tiny
    positive = np.maximum(p, epsilon)
    log_frequency = np.log(np.maximum(f, 1.0))
    log_power = np.log(positive)
    result["log_spectral_slope"] = float(
        np.polyfit(log_frequency, log_power, 1)[0]
    )

    bin_count = min(32, len(p))
    index_groups = np.array_split(np.arange(len(p)), bin_count)
    band_log_power = np.asarray(
        [float(np.log(np.mean(positive[index_group]))) for index_group in index_groups]
    )
    band_log_power -= float(np.mean(band_log_power))
    norm = float(np.linalg.norm(band_log_power))
    if norm <= np.finfo(float).eps:
        return result
    normalized = band_log_power / norm
    sample_positions = np.arange(bin_count, dtype=np.float64) + 0.5
    for coefficient in range(1, coefficient_count + 1):
        basis = np.cos(math.pi * coefficient * sample_positions / bin_count)
        result[f"log_spectral_dct_{coefficient}"] = float(
            np.dot(normalized, basis) * math.sqrt(2.0 / bin_count)
        )
    return result


def _spectral_features(
    values: np.ndarray,
    sampling_hz: float,
) -> dict[str, float]:
    frequencies, psd = _welch_psd(values, sampling_hz)
    valid = frequencies >= 1.0
    f = frequencies[valid]
    p = psd[valid]
    total = float(np.trapezoid(p, f)) if len(f) > 1 else 0.0
    epsilon = np.finfo(float).tiny
    if total <= epsilon:
        centroid = bandwidth = entropy = flatness = dominant_frequency = 0.0
        rolloff_50 = rolloff_85 = rolloff_95 = 0.0
        peak_fraction = top5_fraction = spectral_crest = frequency_kurtosis = 0.0
    else:
        weights = p / max(float(np.sum(p)), epsilon)
        centroid = float(np.sum(f * weights))
        bandwidth = float(np.sqrt(np.sum(((f - centroid) ** 2) * weights)))
        entropy = float(
            -np.sum(weights * np.log2(np.maximum(weights, epsilon)))
            / math.log2(len(weights))
        )
        positive = np.maximum(p, epsilon)
        flatness = float(np.exp(np.mean(np.log(positive))) / np.mean(positive))
        dominant_frequency = float(f[int(np.argmax(p))])
        cumulative = np.cumsum(weights)
        rolloff_50 = float(f[min(int(np.searchsorted(cumulative, 0.50)), len(f) - 1)])
        rolloff_85 = float(f[min(int(np.searchsorted(cumulative, 0.85)), len(f) - 1)])
        rolloff_95 = float(f[min(int(np.searchsorted(cumulative, 0.95)), len(f) - 1)])
        peak_fraction = float(np.max(weights))
        top5_fraction = float(np.sum(np.sort(weights)[-min(5, len(weights)) :]))
        spectral_crest = float(np.max(p) / max(float(np.mean(p)), epsilon))
        frequency_kurtosis = float(
            np.sum(((f - centroid) ** 4) * weights)
            / max(bandwidth**4, epsilon)
        )

    result: dict[str, float] = {
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_entropy": entropy,
        "spectral_flatness": flatness,
        "spectral_rolloff_50_hz": rolloff_50,
        "spectral_rolloff_85_hz": rolloff_85,
        "spectral_rolloff_95_hz": rolloff_95,
        "spectral_peak_fraction": peak_fraction,
        "spectral_top5_fraction": top5_fraction,
        "spectral_crest": spectral_crest,
        "spectral_frequency_kurtosis": frequency_kurtosis,
        "total_ac_psd": total,
    }
    band_powers: dict[tuple[float, float], float] = {}
    for low_hz, high_hz in DEFAULT_BANDS_HZ:
        clipped_high = min(high_hz, sampling_hz / 2.0)
        if clipped_high <= low_hz:
            power = 0.0
        else:
            power = _band_power(frequencies, psd, low_hz, high_hz)
        band_powers[(low_hz, high_hz)] = power
        token = f"{int(low_hz)}_{int(high_hz)}"
        result[f"psd_{token}"] = power
        result[f"psd_{token}_fraction"] = power / total if total > epsilon else 0.0

    power_1_20 = _band_power(frequencies, psd, 1.0, 20.0)
    power_20_100 = _band_power(frequencies, psd, 20.0, 100.0)
    power_100_250 = _band_power(frequencies, psd, 100.0, 250.0)
    power_1_50 = _band_power(frequencies, psd, 1.0, 50.0)
    power_50_250 = _band_power(frequencies, psd, 50.0, 250.0)
    result.update(
        {
            "psd_1_20_fraction": power_1_20 / total if total > epsilon else 0.0,
            "psd_20_100_fraction": (
                power_20_100 / total if total > epsilon else 0.0
            ),
            "psd_100_250_fraction": (
                power_100_250 / total if total > epsilon else 0.0
            ),
            "psd_low_high_ratio": power_1_50 / max(power_50_250, epsilon),
        }
    )
    result.update(_log_spectral_shape_features(frequencies, psd))
    return result


def extract_window_features(
    values: np.ndarray,
    *,
    sampling_hz: float,
    idle_median: float,
    smoothing_ms: float,
    burst_mad_multiplier: float,
) -> dict[str, float]:
    """Calculate common classical signal features for one window."""

    values = np.asarray(values, dtype=np.float64)
    if len(values) < 4:
        raise ValueError("A window requires at least four samples")
    mean = float(np.mean(values))
    median = float(np.median(values))
    std = float(np.std(values, ddof=0))
    centered = values - mean
    diff = np.diff(values)
    duration_seconds = len(values) / sampling_hz
    percentiles = np.percentile(values, (5, 10, 25, 75, 90, 95))
    p05, p10, p25, p75, p90, p95 = (float(value) for value in percentiles)
    mad = _median_absolute_deviation(values)
    epsilon = np.finfo(float).eps
    if std > epsilon:
        standardized = centered / std
        skewness = float(np.mean(standardized**3))
        excess_kurtosis = float(np.mean(standardized**4) - 3.0)
    else:
        skewness = 0.0
        excess_kurtosis = 0.0

    smoothing_samples = max(1, round(smoothing_ms * sampling_hz / 1_000.0))
    smoothed = _smooth(values, smoothing_samples)
    smooth_median = float(np.median(smoothed))
    smooth_mad = _median_absolute_deviation(smoothed)
    robust_scale = max(1.4826 * smooth_mad, epsilon)
    high_mask = smoothed > smooth_median + burst_mad_multiplier * robust_scale
    low_mask = smoothed < smooth_median - burst_mad_multiplier * robust_scale
    high_lengths = _true_run_lengths(high_mask)
    low_lengths = _true_run_lengths(low_mask)
    high_count = int(len(high_lengths))
    low_count = int(len(low_lengths))
    longest_high = int(np.max(high_lengths)) if high_lengths.size else 0
    longest_low = int(np.max(low_lengths)) if low_lengths.size else 0

    signs = np.signbit(centered)
    zero_crossings = int(np.count_nonzero(signs[1:] != signs[:-1]))
    above_idle_mean = mean - idle_median
    percentile_span = p95 - p05
    interquartile_range = p75 - p25
    high_burst_mean = float(np.mean(high_lengths)) if high_lengths.size else 0.0
    low_dip_mean = float(np.mean(low_lengths)) if low_lengths.size else 0.0
    result = {
        "mean_w": mean,
        "median_w": median,
        "minimum_w": float(np.min(values)),
        "maximum_w": float(np.max(values)),
        "peak_to_peak_w": float(np.ptp(values)),
        "std_w": std,
        "rms_w": float(np.sqrt(np.mean(values**2))),
        "p05_w": p05,
        "p10_w": p10,
        "p25_w": p25,
        "p75_w": p75,
        "p90_w": p90,
        "p95_w": p95,
        "iqr_w": interquartile_range,
        "mad_w": mad,
        "p95_p05_w": percentile_span,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "bowley_skewness": _safe_ratio(p75 + p25 - 2.0 * median, interquartile_range),
        "tail_asymmetry": _safe_ratio(
            (p95 - median) - (median - p05), percentile_span
        ),
        "upper_lower_tail_ratio": _safe_ratio(p95 - median, median - p05),
        "interdecile_iqr_ratio": _safe_ratio(p90 - p10, interquartile_range),
        "coefficient_of_variation": std / max(abs(mean), epsilon),
        "mean_above_idle_w": above_idle_mean,
        "median_above_idle_w": median - idle_median,
        "p95_above_idle_w": p95 - idle_median,
        "load_normalized_std": _safe_ratio(std, above_idle_mean),
        "load_normalized_iqr": _safe_ratio(interquartile_range, above_idle_mean),
        "load_normalized_p95_p05": _safe_ratio(percentile_span, above_idle_mean),
        "near_idle_fraction_10w": float(np.mean(values <= idle_median + 10.0)),
        "low_load_fraction_50w": float(np.mean(values <= idle_median + 50.0)),
        "below_idle_fraction": float(np.mean(values <= idle_median)),
        "diff_abs_mean_w": float(np.mean(np.abs(diff))),
        "diff_std_w": float(np.std(diff, ddof=0)),
        "diff_rms_w": float(np.sqrt(np.mean(diff**2))),
        "total_variation_w": float(np.sum(np.abs(diff))),
        "total_variation_per_s": float(np.sum(np.abs(diff)))
        / duration_seconds,
        "max_rise_rate_w_per_s": float(np.max(diff) * sampling_hz),
        "max_fall_rate_w_per_s": float(-np.min(diff) * sampling_hz),
        "zero_crossing_rate": zero_crossings / max(len(values) - 1, 1),
        "high_fraction": float(np.mean(high_mask)),
        "low_fraction": float(np.mean(low_mask)),
        "high_bursts_per_s": high_count / duration_seconds,
        "low_dips_per_s": low_count / duration_seconds,
        "longest_high_burst_ms": longest_high / sampling_hz * 1_000.0,
        "longest_low_dip_ms": longest_low / sampling_hz * 1_000.0,
        "high_burst_mean_ms": high_burst_mean / sampling_hz * 1_000.0,
        "low_dip_mean_ms": low_dip_mean / sampling_hz * 1_000.0,
        "high_burst_duration_cv": _safe_ratio(
            float(np.std(high_lengths)) if high_lengths.size else 0.0,
            high_burst_mean,
        ),
        "low_dip_duration_cv": _safe_ratio(
            float(np.std(low_lengths)) if low_lengths.size else 0.0,
            low_dip_mean,
        ),
    }
    result.update(_temporal_shape_features(values, sampling_hz))
    result.update(_autocorrelation_features(values, sampling_hz))
    result.update(_spectral_features(values, sampling_hz))
    return result


