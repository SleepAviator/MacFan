"""
TCN Policy Network for MacFan
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Audio branch
    audio_channels: int = 64
    audio_num_blocks: int = 3
    audio_dilations: List[int] = None
    audio_kernel_size: int = 3
    audio_dropout: float = 0.1

    # Telemetry branch
    telemetry_channels: int = 32
    telemetry_num_blocks: int = 3
    telemetry_dilations: List[int] = None
    telemetry_kernel_size: int = 3
    telemetry_dropout: float = 0.1

    # Fusion
    fusion_hidden_dims: List[int] = None
    fusion_dropout: float = 0.1

    # Input dimensions (must match config.yaml)
    mel_bands: int = 40
    audio_frames: int = 100
    temp_sensors: int = 12
    temp_history: int = 60
    fan_count: int = 2
    rpm_history: int = 60
    command_history: int = 10

    # Output dimensions
    fan_targets: int = 2
    ambient_estimate: int = 40
    fan_contribution: int = 80  # 2 * 40
    uncertainty: int = 2

    def __post_init__(self):
        if self.audio_dilations is None:
            self.audio_dilations = [1, 2, 4]
        if self.telemetry_dilations is None:
            self.telemetry_dilations = [1, 2, 4]
        if self.fusion_hidden_dims is None:
            self.fusion_hidden_dims = [128, 64]


class DilatedConvBlock(nn.Module):
    """Dilated causal convolution block for TCN"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=(kernel_size - 1) * dilation,  # Causal padding
            dilation=dilation
        )
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        # Residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time)
        residual = self.residual(x)

        out = self.conv(x)
        # Causal: remove future padding
        if self.conv.padding[0] > 0:
            out = out[:, :, :-self.conv.padding[0]]
        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)

        return out + residual


class TCNBranch(nn.Module):
    """Temporal Convolutional Network branch"""

    def __init__(
        self,
        in_channels: int,
        channels: int,
        num_blocks: int,
        dilations: List[int],
        kernel_size: int,
        dropout: float
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        current_channels = in_channels

        for i in range(num_blocks):
            dilation = dilations[i % len(dilations)]
            self.blocks.append(DilatedConvBlock(
                current_channels,
                channels,
                kernel_size,
                dilation,
                dropout
            ))
            current_channels = channels

        self.output_channels = current_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time)
        for block in self.blocks:
            x = block(x)
        # Global average pooling over time
        return x.mean(dim=-1)  # (batch, channels)


class FanPolicyTCN(nn.Module):
    """
    Dual-branch TCN policy network for fan control.

    Inputs:
    - mic_features: (batch, 40, 100) - mel spectrogram
    - temp_history: (batch, 12, 60) - temperature history
    - rpm_history: (batch, 2, 60) - RPM history
    - prev_commands: (batch, 2, 10) - previous fan commands
    - calibration: (batch, 2, 40) - per-fan spectral signatures

    Outputs:
    - fan_targets: (batch, 2) - normalized fan speeds [0,1]
    - ambient_estimate: (batch, 40) - estimated background spectrum
    - fan_contribution: (batch, 2, 40) - per-fan contribution estimate
    - uncertainty: (batch, 2) - epistemic uncertainty per fan
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()

        # Audio branch: processes mel spectrogram (40, 100)
        self.audio_branch = TCNBranch(
            in_channels=self.config.mel_bands,
            channels=self.config.audio_channels,
            num_blocks=self.config.audio_num_blocks,
            dilations=self.config.audio_dilations,
            kernel_size=self.config.audio_kernel_size,
            dropout=self.config.audio_dropout
        )

        # Telemetry branch: processes concatenated temp + rpm + commands
        # temp: (12, 60), rpm: (2, 60), commands: (2, 10) -> pad commands to 60
        telemetry_in_channels = self.config.temp_sensors + self.config.fan_count + self.config.fan_count
        self.telemetry_branch = TCNBranch(
            in_channels=telemetry_in_channels,
            channels=self.config.telemetry_channels,
            num_blocks=self.config.telemetry_num_blocks,
            dilations=self.config.telemetry_dilations,
            kernel_size=self.config.telemetry_kernel_size,
            dropout=self.config.telemetry_dropout
        )

        # Calibration encoder: processes (2, 40) -> embedding
        self.calibration_encoder = nn.Sequential(
            nn.Linear(self.config.fan_count * self.config.mel_bands, 64),
            nn.GELU(),
            nn.Dropout(self.config.fusion_dropout),
            nn.Linear(64, 32),
            nn.GELU()
        )

        # Fusion layers
        fusion_input_dim = (
            self.audio_branch.output_channels +
            self.telemetry_branch.output_channels +
            32  # calibration embedding
        )

        fusion_layers = []
        current_dim = fusion_input_dim
        for hidden_dim in self.config.fusion_hidden_dims:
            fusion_layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(self.config.fusion_dropout)
            ])
            current_dim = hidden_dim

        self.fusion = nn.Sequential(*fusion_layers)
        self.fusion_output_dim = current_dim

        # Output heads
        self.fan_targets_head = nn.Sequential(
            nn.Linear(self.fusion_output_dim, 32),
            nn.GELU(),
            nn.Linear(32, self.config.fan_targets),
            nn.Sigmoid()  # Normalized [0, 1]
        )

        self.ambient_head = nn.Sequential(
            nn.Linear(self.fusion_output_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.config.ambient_estimate)
        )

        self.fan_contribution_head = nn.Sequential(
            nn.Linear(self.fusion_output_dim, 128),
            nn.GELU(),
            nn.Linear(128, self.config.fan_contribution),
            nn.Unflatten(-1, (self.config.fan_count, self.config.mel_bands))
        )

        self.uncertainty_head = nn.Sequential(
            nn.Linear(self.fusion_output_dim, 32),
            nn.GELU(),
            nn.Linear(32, self.config.uncertainty),
            nn.Softplus()  # Positive uncertainty
        )

    def forward(
        self,
        mic_features: torch.Tensor,
        temp_history: torch.Tensor,
        rpm_history: torch.Tensor,
        prev_commands: torch.Tensor,
        calibration: torch.Tensor
    ) -> dict:
        """
        Forward pass.

        Args:
            mic_features: (batch, 40, 100)
            temp_history: (batch, 12, 60)
            rpm_history: (batch, 2, 60)
            prev_commands: (batch, 2, 10)
            calibration: (batch, 2, 40)

        Returns:
            dict with keys: fan_targets, ambient_estimate, fan_contribution, uncertainty
        """
        batch_size = mic_features.shape[0]

        # Audio branch
        audio_feat = self.audio_branch(mic_features)  # (batch, audio_channels)

        # Telemetry branch: concatenate and pad commands
        # temp_history: (batch, 12, 60)
        # rpm_history: (batch, 2, 60)
        # prev_commands: (batch, 2, 10) -> pad to 60
        commands_padded = F.pad(prev_commands, (0, 60 - prev_commands.shape[-1]), value=0)
        telemetry = torch.cat([temp_history, rpm_history, commands_padded], dim=1)  # (batch, 16, 60)
        telemetry_feat = self.telemetry_branch(telemetry)  # (batch, telemetry_channels)

        # Calibration encoder
        cal_flat = calibration.flatten(1)  # (batch, 2*40)
        cal_feat = self.calibration_encoder(cal_flat)  # (batch, 32)

        # Fusion
        fused = torch.cat([audio_feat, telemetry_feat, cal_feat], dim=1)
        fused = self.fusion(fused)

        # Outputs
        fan_targets = self.fan_targets_head(fused)
        ambient_estimate = self.ambient_head(fused)
        fan_contribution = self.fan_contribution_head(fused)
        uncertainty = self.uncertainty_head(fused)

        return {
            "fan_targets": fan_targets,
            "ambient_estimate": ambient_estimate,
            "fan_contribution": fan_contribution,
            "uncertainty": uncertainty
        }

    def get_input_shapes(self) -> dict:
        """Return expected input shapes for Core ML export"""
        return {
            "mic_features": (1, self.config.mel_bands, self.config.audio_frames),
            "temp_history": (1, self.config.temp_sensors, self.config.temp_history),
            "rpm_history": (1, self.config.fan_count, self.config.rpm_history),
            "prev_commands": (1, self.config.fan_count, self.config.command_history),
            "calibration": (1, self.config.fan_count, self.config.mel_bands)
        }

    def get_output_shapes(self) -> dict:
        """Return expected output shapes"""
        return {
            "fan_targets": (1, self.config.fan_targets),
            "ambient_estimate": (1, self.config.ambient_estimate),
            "fan_contribution": (1, self.config.fan_count, self.config.mel_bands),
            "uncertainty": (1, self.config.uncertainty)
        }


class FanPolicyLoss(nn.Module):
    """Multi-task loss for FanPolicyTCN"""

    def __init__(
        self,
        fan_targets_weight: float = 1.0,
        ambient_weight: float = 0.5,
        contribution_weight: float = 0.5,
        uncertainty_weight: float = 0.3
    ):
        super().__init__()
        self.weights = {
            "fan_targets": fan_targets_weight,
            "ambient_estimate": ambient_weight,
            "fan_contribution": contribution_weight,
            "uncertainty": uncertainty_weight
        }

    def forward(self, predictions: dict, targets: dict) -> dict:
        losses = {}

        # Fan targets: MSE
        losses["fan_targets"] = F.mse_loss(predictions["fan_targets"], targets["fan_targets"])

        # Ambient estimate: MSE on log spectrum
        losses["ambient_estimate"] = F.mse_loss(predictions["ambient_estimate"], targets["ambient_estimate"])

        # Fan contribution: MSE
        losses["fan_contribution"] = F.mse_loss(predictions["fan_contribution"], targets["fan_contribution"])

        # Uncertainty: NLL-style loss (predicted uncertainty should match actual error)
        # This is a simplified version - in practice you'd use a proper heteroscedastic loss
        target_uncertainty = targets.get("uncertainty", torch.ones_like(predictions["uncertainty"]) * 0.1)
        losses["uncertainty"] = F.mse_loss(predictions["uncertainty"], target_uncertainty)

        # Weighted total
        total_loss = sum(self.weights[k] * v for k, v in losses.items())

        return {"total": total_loss, **losses}


def create_model(config: Optional[ModelConfig] = None) -> FanPolicyTCN:
    """Factory function to create model"""
    return FanPolicyTCN(config)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Test
def test_model():
    """Test model forward pass"""
    config = ModelConfig()
    model = FanPolicyTCN(config)

    print(f"Model parameters: {count_parameters(model):,}")

    batch_size = 2
    inputs = {
        "mic_features": torch.randn(batch_size, config.mel_bands, config.audio_frames),
        "temp_history": torch.randn(batch_size, config.temp_sensors, config.temp_history),
        "rpm_history": torch.randn(batch_size, config.fan_count, config.rpm_history),
        "prev_commands": torch.randn(batch_size, config.fan_count, config.command_history),
        "calibration": torch.randn(batch_size, config.fan_count, config.mel_bands)
    }

    with torch.no_grad():
        outputs = model(**inputs)

    print("Output shapes:")
    for k, v in outputs.items():
        print(f"  {k}: {v.shape}")

    # Test loss
    targets = {
        "fan_targets": torch.rand(batch_size, config.fan_targets),
        "ambient_estimate": torch.randn(batch_size, config.ambient_estimate),
        "fan_contribution": torch.randn(batch_size, config.fan_count, config.mel_bands),
        "uncertainty": torch.rand(batch_size, config.uncertainty) * 0.2 + 0.05
    }

    loss_fn = FanPolicyLoss()
    losses = loss_fn(outputs, targets)
    print(f"Losses: {losses}")

    print("Model test passed!")


if __name__ == "__main__":
    test_model()