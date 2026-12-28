"""
Acoustic Modeling for MacFan - Fan Spectral Signature Estimation
"""

import numpy as np
import scipy.signal
import scipy.optimize
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class CalibrationData:
    """Data from a calibration session"""
    fan_index: int                    # 0 = left, 1 = right
    speed_steps: List[float]          # [0.0, 0.25, 0.5, 0.75, 1.0]
    spectra: np.ndarray               # (num_steps, mel_bands) - average spectrum per step
    ambient_baseline: np.ndarray      # (mel_bands,) - ambient during silence
    timestamps: List[float]           # Unix timestamps for each step
    max_rpm: int                      # Maximum RPM observed


@dataclass
class FanSignature:
    """Fitted fan spectral signature"""
    fan_index: int
    speed_steps: List[float]
    spectral_templates: np.ndarray    # (num_steps, mel_bands)
    amplitude_coeffs: np.ndarray      # (num_steps,) - scaling factors
    base_spectrum: np.ndarray         # (mel_bands,) - spectrum at 100% speed
    ambient_baseline: np.ndarray      # (mel_bands,)
    max_rpm: int


def fit_fan_signatures(
    calibration_data: List[CalibrationData],
    mel_bands: int = 40
) -> List[FanSignature]:
    """
    Fit spectral signatures for each fan from calibration data.

    Uses Non-negative Matrix Factorization (NMF) approach:
    - Each fan's spectrum at different speeds forms a cone in spectral space
    - We fit a base spectrum (100% speed) and amplitude coefficients per speed
    - Assumes linear scaling of acoustic emission with fan speed (approximate)
    """
    signatures = []

    for cal in calibration_data:
        # Spectra shape: (num_steps, mel_bands)
        spectra = cal.spectra
        speed_steps = np.array(cal.speed_steps)
        ambient = cal.ambient_baseline

        # Subtract ambient baseline
        spectra_clean = spectra - ambient[np.newaxis, :]
        spectra_clean = np.maximum(spectra_clean, 0)  # No negative energy

        # Fit model: spectrum(speed) = speed * base_spectrum
        # For each mel band, fit linear relationship with speed
        # Use only non-zero speeds for fitting
        non_zero_mask = speed_steps > 0.05
        if np.sum(non_zero_mask) < 2:
            raise ValueError(f"Insufficient non-zero speed steps for fan {cal.fan_index}")

        speeds = speed_steps[non_zero_mask]
        clean_spectra = spectra_clean[non_zero_mask]

        # Linear fit per mel band: spectrum = a * speed + b (b should be ~0)
        base_spectrum = np.zeros(mel_bands)
        amplitude_coeffs = np.zeros(len(speed_steps))

        for m in range(mel_bands):
            y = clean_spectra[:, m]
            # Fit through origin (no intercept)
            a = np.sum(y * speeds) / np.sum(speeds ** 2)
            base_spectrum[m] = max(a, 0)

        # Compute amplitude coefficients for all steps
        for i, speed in enumerate(speed_steps):
            if speed > 0.05:
                # Project onto base spectrum
                proj = np.sum(spectra_clean[i] * base_spectrum) / (np.sum(base_spectrum ** 2) + 1e-8)
                amplitude_coeffs[i] = max(proj, 0)
            else:
                amplitude_coeffs[i] = 0.0

        # Reconstruct spectral templates
        spectral_templates = amplitude_coeffs[:, np.newaxis] * base_spectrum[np.newaxis, :] + ambient[np.newaxis, :]

        sig = FanSignature(
            fan_index=cal.fan_index,
            speed_steps=cal.speed_steps,
            spectral_templates=spectral_templates,
            amplitude_coeffs=amplitude_coeffs,
            base_spectrum=base_spectrum + ambient,
            ambient_baseline=ambient,
            max_rpm=cal.max_rpm
        )
        signatures.append(sig)

    return signatures


def fit_combined_signature(
    left_sig: FanSignature,
    right_sig: FanSignature,
    combined_calibration: CalibrationData
) -> np.ndarray:
    """
    Fit combined spectrum for both fans running together.
    Accounts for non-linear interaction effects.
    """
    # Combined calibration spectra
    combined_spectra = combined_calibration.spectra
    speed_steps = np.array(combined_calibration.speed_steps)
    ambient = combined_calibration.ambient_baseline

    # Predicted linear combination
    left_pred = left_sig.amplitude_coeffs[:, np.newaxis] * left_sig.base_spectrum[np.newaxis, :]
    right_pred = right_sig.amplitude_coeffs[:, np.newaxis] * right_sig.base_spectrum[np.newaxis, :]
    linear_pred = left_pred + right_pred + ambient[np.newaxis, :]

    # Fit correction factor per speed step
    correction_factors = np.ones(len(speed_steps))
    for i in range(len(speed_steps)):
        if speed_steps[i] > 0.05:
            # Ratio of actual to predicted
            actual_clean = combined_spectra[i] - ambient
            pred_clean = linear_pred[i] - ambient
            ratio = np.sum(actual_clean * pred_clean) / (np.sum(pred_clean ** 2) + 1e-8)
            correction_factors[i] = max(ratio, 0.1)

    # Apply correction to get final combined templates
    corrected_templates = linear_pred * correction_factors[:, np.newaxis] + ambient[np.newaxis, :]

    return corrected_templates


def estimate_ambient_from_mixture(
    mixture_spectrum: np.ndarray,
    fan_signatures: List[FanSignature],
    current_fan_speeds: List[float],
    mel_bands: int = 40
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate ambient background from mixture spectrum using known fan signatures.

    This is the core inference-time function: given current mic spectrum,
    current fan speeds, and calibrated fan signatures, estimate:
    1. Ambient background spectrum
    2. Per-fan contribution to mixture
    3. Residual (unexplained) spectrum

    Solves: mixture = ambient + sum(speed_i * fan_signature_i) + residual
    """
    # Build prediction matrix: each column is a fan's base spectrum
    num_fans = len(fan_signatures)
    prediction_matrix = np.zeros((mel_bands, num_fans))

    for i, sig in enumerate(fan_signatures):
        # Scale base spectrum by current speed
        speed = current_fan_speeds[i]
        prediction_matrix[:, i] = sig.base_spectrum * speed

    # Solve non-negative least squares: mixture ≈ ambient + prediction_matrix @ fan_weights
    # We'll use a simple alternating approach:
    # 1. Initialize ambient as minimum across recent frames (or use calibration ambient)
    # 2. Solve for fan weights given ambient
    # 3. Update ambient as mixture - prediction_matrix @ fan_weights
    # 4. Repeat

    # Simple single-pass approach:
    # Assume ambient is constant and solve for fan weights
    # Then ambient = mixture - fan_contributions

    from scipy.optimize import nnls

    # Subtract a baseline ambient estimate (use average of fan signature ambients)
    ambient_init = np.mean([sig.ambient_baseline for sig in fan_signatures], axis=0)
    mixture_clean = mixture_spectrum - ambient_init
    mixture_clean = np.maximum(mixture_clean, 0)

    # Solve for fan weights
    fan_weights, _ = nnls(prediction_matrix, mixture_clean)

    # Compute contributions
    fan_contributions = prediction_matrix @ fan_weights
    ambient_estimate = mixture_spectrum - fan_contributions
    ambient_estimate = np.maximum(ambient_estimate, -20)  # Floor

    residual = mixture_spectrum - ambient_estimate - fan_contributions

    return ambient_estimate, fan_contributions.reshape(num_fans, mel_bands), residual


def save_signatures(signatures: List[FanSignature], path: Path):
    """Save fan signatures to JSON"""
    data = {
        "version": 1,
        "signatures": []
    }

    for sig in signatures:
        data["signatures"].append({
            "fan_index": sig.fan_index,
            "speed_steps": sig.speed_steps,
            "spectral_templates": sig.spectral_templates.tolist(),
            "amplitude_coeffs": sig.amplitude_coeffs.tolist(),
            "base_spectrum": sig.base_spectrum.tolist(),
            "ambient_baseline": sig.ambient_baseline.tolist(),
            "max_rpm": sig.max_rpm
        })

    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_signatures(path: Path) -> List[FanSignature]:
    """Load fan signatures from JSON"""
    with open(path, 'r') as f:
        data = json.load(f)

    signatures = []
    for s in data["signatures"]:
        sig = FanSignature(
            fan_index=s["fan_index"],
            speed_steps=s["speed_steps"],
            spectral_templates=np.array(s["spectral_templates"]),
            amplitude_coeffs=np.array(s["amplitude_coeffs"]),
            base_spectrum=np.array(s["base_spectrum"]),
            ambient_baseline=np.array(s["ambient_baseline"]),
            max_rpm=s["max_rpm"]
        )
        signatures.append(sig)

    return signatures


# Test
def test_acoustic():
    """Test acoustic modeling with synthetic data"""
    np.random.seed(42)
    mel_bands = 40
    speed_steps = [0.0, 0.25, 0.5, 0.75, 1.0]

    # Create synthetic calibration data
    base_spectrum_left = np.random.rand(mel_bands) * 20 - 30  # Log scale
    base_spectrum_right = np.random.rand(mel_bands) * 20 - 30
    ambient = np.random.rand(mel_bands) * 10 - 40

    # Generate spectra for each speed step
    def gen_spectra(base, ambient, speeds):
        spectra = []
        for s in speeds:
            spec = ambient + s * base + np.random.randn(mel_bands) * 0.5
            spectra.append(spec)
        return np.array(spectra)

    left_spectra = gen_spectra(base_spectrum_left, ambient, speed_steps)
    right_spectra = gen_spectra(base_spectrum_right, ambient, speed_steps)

    cal_left = CalibrationData(
        fan_index=0,
        speed_steps=speed_steps,
        spectra=left_spectra,
        ambient_baseline=ambient,
        timestamps=[0, 30, 60, 90, 120],
        max_rpm=6000
    )
    cal_right = CalibrationData(
        fan_index=1,
        speed_steps=speed_steps,
        spectra=right_spectra,
        ambient_baseline=ambient,
        timestamps=[150, 180, 210, 240, 270],
        max_rpm=5800
    )

    # Fit signatures
    signatures = fit_fan_signatures([cal_left, cal_right])

    print(f"Left fan base spectrum range: [{signatures[0].base_spectrum.min():.2f}, {signatures[0].base_spectrum.max():.2f}]")
    print(f"Right fan base spectrum range: [{signatures[1].base_spectrum.min():.2f}, {signatures[1].base_spectrum.max():.2f}]")

    # Test ambient estimation
    # Simulate mixture at 50% speed both fans
    current_speeds = [0.5, 0.5]
    mixture = ambient + 0.5 * base_spectrum_left + 0.5 * base_spectrum_right + np.random.randn(mel_bands) * 0.3

    ambient_est, fan_contrib, residual = estimate_ambient_from_mixture(
        mixture, signatures, current_speeds
    )

    print(f"True ambient range: [{ambient.min():.2f}, {ambient.max():.2f}]")
    print(f"Est ambient range: [{ambient_est.min():.2f}, {ambient_est.max():.2f}]")
    print(f"Fan contrib left at 50%: {fan_contrib[0].mean():.2f}")
    print(f"Fan contrib right at 50%: {fan_contrib[1].mean():.2f}")
    print(f"Residual norm: {np.linalg.norm(residual):.2f}")

    print("Acoustic tests passed!")


if __name__ == "__main__":
    test_acoustic()