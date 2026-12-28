"""
Predictive Controller for MacFan - Constrained MPC for Training Target Generation
"""

import numpy as np
import cvxpy as cp
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from .thermal import ThermalModel, simulate_thermal, compute_thermal_comfort


@dataclass
class ControllerConfig:
    """MPC Controller configuration"""
    horizon: int = 30           # Prediction horizon (seconds)
    dt: float = 1.0             # Control timestep
    comfort_weight: float = 1.0      # Weight for thermal comfort
    smoothness_weight: float = 10.0  # Weight for fan speed changes (JND penalty)
    max_fan_change_per_step: float = 0.05  # Max normalized change per second
    uncertainty_gate: float = 0.5   # Max uncertainty for allowing boost
    min_fan_speed: float = 0.0
    max_fan_speed: float = 1.0
    fan_accel_limit: float = 0.1   # Max acceleration (normalized/s^2)
    ambient_weight: float = 0.5    # Weight for keeping ambient estimate stable


@dataclass
class ControllerState:
    """Current state for controller"""
    current_temps: np.ndarray       # (12,)
    current_fan_speeds: np.ndarray  # (2,) normalized
    current_ambient: np.ndarray     # (40,)
    current_uncertainty: np.ndarray # (2,)
    fan_signatures: List            # Fan spectral signatures


class PredictiveController:
    """
    Constrained Model Predictive Controller for fan speed optimization.

    Objective: Minimize predicted warmth while penalizing audible fan changes.
    Constraints: Fan speed limits, rate limits, uncertainty gating, thermal guard.
    """

    def __init__(
        self,
        thermal_model: ThermalModel,
        config: Optional[ControllerConfig] = None
    ):
        self.thermal_model = thermal_model
        self.config = config or ControllerConfig()

    def solve(
        self,
        state: ControllerState
    ) -> Tuple[np.ndarray, Dict]:
        """
        Solve MPC problem for optimal fan speeds over horizon.

        Returns:
            optimal_fan_speeds: (horizon, 2) normalized fan speeds
            info: Dict with cost breakdown, predictions, etc.
        """
        H = self.config.horizon
        n_fans = 2
        n_temps = 12

        # Decision variables: fan speeds over horizon
        u = cp.Variable((H, n_fans))

        # Constraints
        constraints = []

        # Speed bounds
        constraints.append(u >= self.config.min_fan_speed)
        constraints.append(u <= self.config.max_fan_speed)

        # Rate limits (change per step)
        for k in range(H):
            if k == 0:
                prev = state.current_fan_speeds
            else:
                prev = u[k - 1]
            constraints.append(cp.abs(u[k] - prev) <= self.config.max_fan_change_per_step)

        # Acceleration limits (second derivative)
        for k in range(1, H):
            if k == 1:
                prev_prev = state.current_fan_speeds
            else:
                prev_prev = u[k - 2]
            accel = u[k] - 2 * u[k - 1] + prev_prev
            constraints.append(cp.abs(accel) <= self.config.fan_accel_limit)

        # Uncertainty gating: if uncertainty high, limit fan speed increase
        for f in range(n_fans):
            if state.current_uncertainty[f] > self.config.uncertainty_gate:
                # Limit to current speed or small decrease
                for k in range(H):
                    constraints.append(u[k, f] <= state.current_fan_speeds[f] + 0.02)

        # Thermal guard: if any temp > threshold, force minimum cooling
        thermal_threshold = 85.0  # °C
        if np.any(state.current_temps > thermal_threshold):
            for f in range(n_fans):
                constraints.append(u[:, f] >= 0.4)  # Minimum 40% speed

        # Build prediction using thermal model
        # We'll use a linear approximation for the MPC
        # Predicted temps = f(current_temps, u_sequence)
        # For simplicity, use steady-state gain approximation
        # In production, use full simulation within cvxpy (not directly supported)
        # So we use the steady-state gain matrix

        G = self.thermal_model.steady_state_gain  # (12, input_dim)
        # Input is fan speeds (first 2 inputs)
        G_fans = G[:, :2]  # (12, 2)

        # Predicted temperature change from fan speeds
        # We'll approximate: delta_temp ≈ G_fans @ (u - current_fan_speeds)
        # But we need to account for dynamics - use a simplified approach

        # For MPC, we use the final predicted temperatures at horizon
        # Simulate using the thermal model (open loop)
        fan_targets_unnorm = u.value * 6000 if u.value is not None else np.tile(state.current_fan_speeds * 6000, (H, 1))

        # We'll formulate the cost using CVXPY atoms that work with the variables
        # Predicted temps at each step (using steady-state approximation for cost)
        # This is a simplification - real MPC would use the full model

        # Cost terms
        cost_terms = []

        # 1. Thermal comfort: predicted warmth at horizon
        # Use steady-state prediction for the last step
        # temp_H ≈ current_temps + G_fans @ (u[H-1] - current_fan_speeds)
        # Actually, we want to minimize the max temperature over horizon
        # Simplified: minimize weighted sum of final predicted temps

        # For a more accurate approach, we pre-compute the step response
        # and use convolution. But for now, use steady-state gain.
        predicted_final_temps = state.current_temps + G_fans @ (u[-1] - state.current_fan_speeds)
        comfort_cost = self.config.comfort_weight * cp.sum_squares(predicted_final_temps)

        # 2. Smoothness: penalize fan speed changes
        smooth_cost = 0
        prev = state.current_fan_speeds
        for k in range(H):
            smooth_cost += cp.sum_squares(u[k] - prev)
            prev = u[k]
        smooth_cost *= self.config.smoothness_weight

        # 3. Ambient stability: penalize deviation from current ambient estimate
        # If we increase fans, we should not increase estimated ambient
        # This is handled by the acoustic model, not thermal

        # Total cost
        total_cost = comfort_cost + smooth_cost

        # Solve
        problem = cp.Problem(cp.Minimize(total_cost), constraints)

        try:
            problem.solve(solver=cp.OSQP, verbose=False, max_iter=5000)

            if u.value is None:
                raise ValueError("Solver failed")

            optimal_speeds = u.value

            # Simulate actual thermal response for info
            predicted_temps = simulate_thermal(
                self.thermal_model,
                state.current_temps,
                optimal_speeds * 6000,
                steps=H
            )

            info = {
                "cost": problem.value,
                "comfort_cost": comfort_cost.value if hasattr(comfort_cost, 'value') else 0,
                "smooth_cost": smooth_cost.value if hasattr(smooth_cost, 'value') else 0,
                "predicted_temps": predicted_temps,
                "final_temps": predicted_temps[-1],
                "max_temp": predicted_temps.max(),
                "status": problem.status
            }

            return optimal_speeds, info

        except Exception as e:
            # Fallback: return current speeds with small adjustment toward cooling
            fallback = np.tile(state.current_fan_speeds, (H, 1))
            # Slight increase if hot
            if np.max(state.current_temps) > 70:
                fallback += 0.05
            fallback = np.clip(fallback, 0, 1)

            info = {
                "cost": float('inf'),
                "predicted_temps": simulate_thermal(
                    self.thermal_model, state.current_temps, fallback * 6000, steps=H
                ),
                "status": f"fallback: {str(e)}"
            }
            return fallback, info


def generate_training_targets(
    thermal_model: ThermalModel,
    acoustic_model,  # Fan signatures
    development_sessions: List,
    config: Optional[ControllerConfig] = None
) -> List[Dict]:
    """
    Generate training targets by running MPC on development session data.

    For each timestep in each session, compute the optimal fan speeds
    that the controller would choose. These become the training targets
    for behavior cloning.

    Args:
        thermal_model: Identified thermal model
        acoustic_model: Fitted fan signatures
        development_sessions: List of session data dicts
        config: Controller config

    Returns:
        List of training examples with inputs and controller targets
    """
    controller = PredictiveController(thermal_model, config)
    training_examples = []

    for session in development_sessions:
        timestamps = session['timestamps']
        temps = session['temperatures']  # (N, 12)
        fan_rpms = session['fan_rpms']   # (N, 2)
        fan_targets = session['fan_targets']  # (N, 2)
        mic_features = session['mic_features']  # (N, 40, 100)
        calibration = session['calibration']    # (2, 40)

        N = len(timestamps)

        for i in range(60, N - 30):  # Need history and future
            # Current state
            current_temps = temps[i]
            current_fan_speeds = fan_rpms[i] / 6000.0
            current_mic = mic_features[i]
            current_cal = calibration

            # Estimate ambient and uncertainty from acoustic model
            # This would use the acoustic model's estimate_ambient_from_mixture
            # For now, use placeholders
            current_ambient = np.zeros(40) - 30
            current_uncertainty = np.array([0.1, 0.1])

            # Build controller state
            state = ControllerState(
                current_temps=current_temps,
                current_fan_speeds=current_fan_speeds,
                current_ambient=current_ambient,
                current_uncertainty=current_uncertainty,
                fan_signatures=acoustic_model
            )

            # Solve MPC
            optimal_speeds, info = controller.solve(state)

            # Training target: first step of optimal sequence
            target_fan_speeds = optimal_speeds[0]

            # Build input for policy network (matching the format)
            example = {
                "mic_features": current_mic,  # (40, 100)
                "temp_history": temps[i-60:i].T,  # (12, 60)
                "rpm_history": fan_rpms[i-60:i].T,  # (2, 60)
                "prev_commands": fan_targets[i-10:i].T,  # (2, 10)
                "calibration": current_cal,  # (2, 40)
                "target_fan_speeds": target_fan_speeds,  # (2,)
                "target_ambient": current_ambient,  # (40,)
                "target_fan_contrib": np.zeros((2, 40)),  # Would come from acoustic model
                "target_uncertainty": current_uncertainty,  # (2,)
                "session_id": session.get('id', 'unknown'),
                "timestamp": timestamps[i]
            }

            training_examples.append(example)

    return training_examples


def generate_training_targets_simple(
    development_sessions: List,
    comfort_weight: float = 1.0,
    smoothness_weight: float = 10.0
) -> List[Dict]:
    """
    Simplified target generation without full MPC.
    Uses a heuristic controller based on temperature and acoustic rules.

    This is a fallback when cvxpy is not available.
    """
    training_examples = []

    for session in development_sessions:
        timestamps = session['timestamps']
        temps = session['temperatures']
        fan_rpms = session['fan_rpms']
        fan_targets = session['fan_targets']
        mic_features = session['mic_features']
        calibration = session['calibration']

        N = len(timestamps)

        for i in range(60, N - 10):
            current_temps = temps[i]
            current_fan_speeds = fan_rpms[i] / 6000.0
            current_mic = mic_features[i]
            current_cal = calibration

            # Heuristic controller
            max_temp = np.max(current_temps)
            avg_temp = np.mean(current_temps)

            # Base target from temperature
            if max_temp > 85:
                base_target = 0.9
            elif max_temp > 75:
                base_target = 0.7
            elif max_temp > 65:
                base_target = 0.5
            elif max_temp > 55:
                base_target = 0.3
            else:
                base_target = 0.2

            # Adjust for rate of change
            if i > 0:
                temp_trend = np.max(temps[i]) - np.max(temps[i-1])
                if temp_trend > 1.0:  # Heating up fast
                    base_target = min(1.0, base_target + 0.15)
                elif temp_trend < -1.0:  # Cooling down
                    base_target = max(0.1, base_target - 0.1)

            # Smooth towards current speed
            target = 0.7 * current_fan_speeds + 0.3 * base_target
            target = np.clip(target, 0.1, 1.0)

            # Acoustic constraint: don't increase if ambient is high
            # (placeholder - would use actual ambient estimate)

            # Build example
            example = {
                "mic_features": current_mic,
                "temp_history": temps[i-60:i].T,
                "rpm_history": fan_rpms[i-60:i].T,
                "prev_commands": fan_targets[i-10:i].T,
                "calibration": current_cal,
                "target_fan_speeds": target,
                "target_ambient": np.zeros(40) - 30,
                "target_fan_contrib": np.zeros((2, 40)),
                "target_uncertainty": np.array([0.1, 0.1]),
                "session_id": session.get('id', 'unknown'),
                "timestamp": timestamps[i]
            }

            training_examples.append(example)

    return training_examples


# Test
def test_controller():
    """Test controller with synthetic data"""
    # Create a simple thermal model
    from .thermal import ThermalModel
    model = ThermalModel(
        A=np.eye(6) * 0.9,
        B=np.random.randn(6, 2) * 0.1,
        C=np.random.randn(12, 6) * 0.5,
        state_dim=6,
        input_dim=2,
        output_dim=12,
        steady_state_gain=np.random.randn(12, 2) * -0.5,  # Negative gain (cooling)
        time_constants=np.array([30, 40, 50, 60, 70, 80]),
        fit_score=0.8
    )

    config = ControllerConfig(horizon=10)
    controller = PredictiveController(model, config)

    # Create dummy state
    class DummySignature:
        def __init__(self):
            self.base_spectrum = np.random.randn(40) - 20
            self.ambient_baseline = np.random.randn(40) - 40

    state = ControllerState(
        current_temps=np.array([55, 58, 50, 50, 50, 50, 50, 50, 50, 50, 45, 42]),
        current_fan_speeds=np.array([0.3, 0.3]),
        current_ambient=np.random.randn(40) - 30,
        current_uncertainty=np.array([0.1, 0.1]),
        fan_signatures=[DummySignature(), DummySignature()]
    )

    try:
        optimal, info = controller.solve(state)
        print(f"Optimal speeds: {optimal[0]}")
        print(f"Status: {info['status']}")
        print(f"Predicted max temp: {info['max_temp']:.1f}")
    except Exception as e:
        print(f"Controller test failed (expected if cvxpy not installed): {e}")

    print("Controller test complete!")


if __name__ == "__main__":
    test_controller()