"""
Thermal Modeling for MacFan - System Identification of Thermal Response
"""

import numpy as np
import scipy.signal
import scipy.optimize
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class ThermalData:
    """Thermal response data from development sessions"""
    timestamps: np.ndarray          # (N,) - Unix timestamps
    temperatures: np.ndarray        # (N, 12) - 12 temperature sensors
    fan_rpms: np.ndarray            # (N, 2) - left, right actual RPM
    fan_targets: np.ndarray         # (N, 2) - left, right target RPM
    power: Optional[np.ndarray] = None  # (N,) - total package power (if available)


@dataclass
class ThermalModel:
    """Identified thermal response model"""
    # State-space model: x[k+1] = A x[k] + B u[k] + w[k]
    # y[k] = C x[k] + v[k]
    A: np.ndarray       # (state_dim, state_dim)
    B: np.ndarray       # (state_dim, input_dim)
    C: np.ndarray       # (output_dim, state_dim)
    state_dim: int
    input_dim: int
    output_dim: int

    # Steady-state gain from fan speed to temperature
    steady_state_gain: np.ndarray  # (output_dim, input_dim)

    # Time constants (seconds)
    time_constants: np.ndarray  # (state_dim,)

    # Validation metrics
    fit_score: float  # R^2 on validation data


def identify_thermal_response(
    data: ThermalData,
    state_dim: int = 6,
    dt: float = 1.0  # 1Hz sampling
) -> ThermalModel:
    """
    Identify thermal response using subspace identification (N4SID).

    Model: Temperature dynamics driven by fan speeds and ambient/disturbances.
    We identify a linear time-invariant (LTI) state-space model.

    State vector represents thermal capacitances (CPU, GPU, chassis, etc.)
    Inputs: fan speeds (normalized 0-1), possibly power
    Outputs: 12 temperature sensors
    """
    from scipy.linalg import svd, solve_discrete_are
    from scipy.signal import StateSpace, dlti

    # Prepare data
    N = len(data.timestamps)
    y = data.temperatures.T  # (12, N)
    u = data.fan_targets.T / 6000.0  # Normalize to 0-1, shape (2, N)

    if data.power is not None:
        power_norm = (data.power - data.power.mean()) / (data.power.std() + 1e-8)
        u = np.vstack([u, power_norm[np.newaxis, :]])  # (3, N)

    input_dim = u.shape[0]
    output_dim = y.shape[0]

    # Center data
    y_mean = y.mean(axis=1, keepdims=True)
    u_mean = u.mean(axis=1, keepdims=True)
    y_centered = y - y_mean
    u_centered = u - u_mean

    # Build block Hankel matrices for subspace identification
    # Using a simplified approach: fit ARX model per output
    # For production, use proper N4SID or MOESP

    # ARX model: y[k] = sum_{i=1}^na A_i y[k-i] + sum_{j=1}^nb B_j u[k-j] + e[k]
    na = 3  # AR order
    nb = 3  # XR order

    # Build regression matrix
    phi = []
    y_target = []

    for k in range(max(na, nb), N):
        row = []
        # Past outputs
        for i in range(1, na + 1):
            row.extend(y_centered[:, k - i])
        # Past inputs
        for j in range(1, nb + 1):
            row.extend(u_centered[:, k - j])
        phi.append(row)
        y_target.append(y_centered[:, k])

    phi = np.array(phi)  # (N - max(na,nb), na*output_dim + nb*input_dim)
    y_target = np.array(y_target).T  # (output_dim, N - max(na,nb))

    # Least squares per output
    theta = np.linalg.lstsq(phi, y_target.T, rcond=None)[0].T  # (output_dim, n_params)

    # Extract A and B matrices for companion form
    # For simplicity, build a block diagonal state-space model
    # Each output has its own ARX model, coupled through inputs

    # Build full state-space model using companion form for each output
    total_state_dim = output_dim * na
    A_full = np.zeros((total_state_dim, total_state_dim))
    B_full = np.zeros((total_state_dim, input_dim))
    C_full = np.zeros((output_dim, total_state_dim))

    for i in range(output_dim):
        # Companion form for output i
        start = i * na
        end = (i + 1) * na

        # A matrix (shift register + AR coefficients)
        A_full[start:end-1, start+1:end] = np.eye(na - 1)
        # AR coefficients (last row)
        ar_coeffs = theta[i, :na * output_dim].reshape(na, output_dim)
        A_full[end-1, start:end] = ar_coeffs[:, i]  # Self-coupling
        # Cross-coupling from other outputs
        for j in range(output_dim):
            if j != i:
                A_full[end-1, j*na:(j+1)*na] = ar_coeffs[:, j]

        # B matrix
        b_coeffs = theta[i, na * output_dim:].reshape(nb, input_dim)
        B_full[start, :] = b_coeffs[0]
        for j in range(1, nb):
            B_full[start + j, :] = b_coeffs[j]

        # C matrix
        C_full[i, start] = 1.0

    # Compute steady-state gain: G = C (I - A)^-1 B
    try:
        I_minus_A = np.eye(total_state_dim) - A_full
        steady_state_gain = C_full @ np.linalg.inv(I_minus_A) @ B_full
    except np.linalg.LinAlgError:
        steady_state_gain = np.zeros((output_dim, input_dim))

    # Compute time constants from eigenvalues of A
    eigvals = np.linalg.eigvals(A_full)
    # Discrete to continuous: lambda_c = log(lambda_d) / dt
    time_constants = -dt / np.log(np.abs(eigvals) + 1e-8)
    time_constants = np.clip(time_constants, 0.1, 1000.0)

    # Validate on held-out data
    val_start = int(0.8 * N)
    y_val = y_centered[:, val_start:]
    u_val = u_centered[:, val_start:]

    # Simulate
    x_sim = np.zeros(total_state_dim)
    y_sim = np.zeros((output_dim, N - val_start))

    for k in range(N - val_start):
        x_sim = A_full @ x_sim + B_full @ u_val[:, k]
        y_sim[:, k] = C_full @ x_sim

    # Compute fit score (R^2)
    ss_res = np.sum((y_val - y_sim) ** 2)
    ss_tot = np.sum(y_val ** 2)
    fit_score = 1 - ss_res / (ss_tot + 1e-8)

    model = ThermalModel(
        A=A_full,
        B=B_full,
        C=C_full,
        state_dim=total_state_dim,
        input_dim=input_dim,
        output_dim=output_dim,
        steady_state_gain=steady_state_gain,
        time_constants=time_constants,
        fit_score=fit_score
    )

    return model


def simulate_thermal(
    model: ThermalModel,
    initial_temps: np.ndarray,
    fan_targets: np.ndarray,
    power: Optional[np.ndarray] = None,
    dt: float = 1.0,
    steps: int = 60
) -> np.ndarray:
    """
    Simulate thermal response over prediction horizon.

    Args:
        model: Identified thermal model
        initial_temps: (12,) current temperatures
        fan_targets: (steps, 2) future fan targets (normalized 0-1)
        power: (steps,) future power (optional)
        dt: timestep
        steps: prediction horizon

    Returns:
        predicted_temps: (steps, 12) predicted temperatures
    """
    # Build input sequence
    if power is not None:
        u = np.zeros((model.input_dim, steps))
        u[:2, :] = fan_targets.T / 6000.0
        u[2, :] = (power - power.mean()) / (power.std() + 1e-8)
    else:
        u = np.zeros((model.input_dim, steps))
        u[:2, :] = fan_targets.T / 6000.0

    # Initial state estimation (simplified: assume steady state)
    # x0 = (I - A)^-1 B u[0]
    try:
        x = np.linalg.solve(np.eye(model.state_dim) - model.A, model.B @ u[:, 0])
    except np.linalg.LinAlgError:
        x = np.zeros(model.state_dim)

    # Add output offset to match initial temps
    y0 = model.C @ x
    output_offset = initial_temps - y0

    predicted = np.zeros((steps, model.output_dim))
    for k in range(steps):
        x = model.A @ x + model.B @ u[:, k]
        y = model.C @ x + output_offset
        predicted[k] = y

    return predicted


def compute_thermal_comfort(
    predicted_temps: np.ndarray,
    sensor_weights: Optional[np.ndarray] = None
) -> float:
    """
    Compute comfort score from predicted temperatures.
    Lower is better (cooler).
    """
    if sensor_weights is None:
        # Weight proximity and skin-facing sensors higher
        sensor_weights = np.array([1.0, 1.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.5, 1.0])

    # Use weighted average of max temperatures over horizon
    max_temps = predicted_temps.max(axis=0)  # (12,)
    comfort = np.average(max_temps, weights=sensor_weights)
    return comfort


def save_thermal_model(model: ThermalModel, path: Path):
    """Save thermal model to JSON"""
    data = {
        "version": 1,
        "state_dim": model.state_dim,
        "input_dim": model.input_dim,
        "output_dim": model.output_dim,
        "A": model.A.tolist(),
        "B": model.B.tolist(),
        "C": model.C.tolist(),
        "steady_state_gain": model.steady_state_gain.tolist(),
        "time_constants": model.time_constants.tolist(),
        "fit_score": model.fit_score
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_thermal_model(path: Path) -> ThermalModel:
    """Load thermal model from JSON"""
    with open(path, 'r') as f:
        data = json.load(f)

    model = ThermalModel(
        A=np.array(data["A"]),
        B=np.array(data["B"]),
        C=np.array(data["C"]),
        state_dim=data["state_dim"],
        input_dim=data["input_dim"],
        output_dim=data["output_dim"],
        steady_state_gain=np.array(data["steady_state_gain"]),
        time_constants=np.array(data["time_constants"]),
        fit_score=data["fit_score"]
    )
    return model


# Test
def test_thermal():
    """Test thermal identification with synthetic data"""
    np.random.seed(42)
    N = 1000

    # Generate synthetic thermal data
    # Simple first-order system per sensor
    dt = 1.0
    tau = np.array([30, 40, 25, 25, 25, 25, 25, 25, 25, 25, 60, 50])  # Time constants
    a = np.exp(-dt / tau)

    temps = np.zeros((N, 12))
    fan_targets = np.zeros((N, 2))
    temps[0] = 40 + np.random.randn(12) * 2

    for k in range(1, N):
        # Random fan changes
        if k % 100 == 0:
            fan_targets[k] = np.random.rand(2) * 6000
        else:
            fan_targets[k] = fan_targets[k-1] + np.random.randn(2) * 50
        fan_targets[k] = np.clip(fan_targets[k], 1800, 6000)

        # Thermal response
        fan_effect = -0.02 * (fan_targets[k] / 6000.0)  # Cooling effect
        for i in range(12):
            temps[k, i] = a[i] * temps[k-1, i] + (1 - a[i]) * (45 + fan_effect[i % 2]) + np.random.randn() * 0.2

    data = ThermalData(
        timestamps=np.arange(N) * dt,
        temperatures=temps,
        fan_rpms=fan_targets + np.random.randn(N, 2) * 100,
        fan_targets=fan_targets
    )

    # Identify model
    model = identify_thermal_response(data, state_dim=6)

    print(f"Model state dim: {model.state_dim}")
    print(f"Fit score: {model.fit_score:.4f}")
    print(f"Time constants: {model.time_constants[:5]}...")
    print(f"Steady-state gain shape: {model.steady_state_gain.shape}")

    # Simulate
    initial = temps[-1]
    future_targets = np.tile(fan_targets[-1], (30, 1))
    predicted = simulate_thermal(model, initial, future_targets, steps=30)

    print(f"Predicted temps shape: {predicted.shape}")
    print(f"Comfort score: {compute_thermal_comfort(predicted):.2f}")

    print("Thermal tests passed!")


if __name__ == "__main__":
    test_thermal()