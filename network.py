"""Efficient policy-value network for Gomoku."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (
    BOARD_SIZE,
    INPUT_CHANNELS,
    RESIDUAL_BLOCKS,
    RESIDUAL_FILTERS,
)


def get_device() -> torch.device:
    # Allow manual override, e.g. TORCH_DEVICE=cpu
    env = os.environ.get("TORCH_DEVICE")
    if env:
        return torch.device(env)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    # Intel Arc / Data Center GPU (XPU backend)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    # AMD/Intel/NVIDIA via DirectML on Windows (torch-directml)
    try:
        import torch_directml
        dev = torch_directml.default_device()
        if dev is not None:
            return dev
    except Exception:
        pass

    return torch.device("cpu")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class GomokuNet(nn.Module):
    """Dual-head network: policy logits over board positions and scalar value in [-1, 1]."""

    def __init__(
        self,
        board_size: int = BOARD_SIZE,
        in_channels: int = INPUT_CHANNELS,
        blocks: int = RESIDUAL_BLOCKS,
        filters: int = RESIDUAL_FILTERS,
    ):
        super().__init__()
        self.board_size = board_size
        self.conv_init = nn.Conv2d(in_channels, filters, kernel_size=3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(filters)
        self.residuals = nn.Sequential(*[ResidualBlock(filters) for _ in range(blocks)])

        # Policy head
        self.policy_conv = nn.Conv2d(filters, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)

        # Value head
        self.value_conv = nn.Conv2d(filters, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, H, W)
        out = F.relu(self.bn_init(self.conv_init(x)))
        out = self.residuals(out)

        # Policy
        pol = F.relu(self.policy_bn(self.policy_conv(out)))
        pol = pol.view(pol.size(0), -1)
        policy_logits = self.policy_fc(pol)

        # Value
        val = F.relu(self.value_bn(self.value_conv(out)))
        val = val.view(val.size(0), -1)
        val = F.relu(self.value_fc1(val))
        value = torch.tanh(self.value_fc2(val))

        return policy_logits, value.squeeze(-1)

    def predict(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Single-board prediction with masked policy and numpy value."""
        self.eval()
        with torch.no_grad():
            logits, value = self.forward(x.unsqueeze(0))
            logits = logits.squeeze(0)
            logits = torch.where(valid_mask.bool(), logits, torch.tensor(-1e9, device=logits.device))
            policy = F.softmax(logits, dim=0)
            return policy, value.item()

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str):
        self.load_state_dict(torch.load(path, map_location="cpu"))


class ModelWrapper:
    """Convenience wrapper handling device placement and inference."""

    def __init__(self, net: GomokuNet = None, device: torch.device = None):
        self.device = device or get_device()
        self.net = (net or GomokuNet()).to(self.device)

    def predict(self, board_tensor: torch.Tensor, valid_mask: torch.Tensor):
        board_tensor = board_tensor.to(self.device)
        valid_mask = valid_mask.to(self.device)
        return self.net.predict(board_tensor, valid_mask)

    def forward_batch(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x.to(self.device))

    def parameters(self):
        return self.net.parameters()

    def save(self, path: str):
        self.net.save_checkpoint(path)

    def load(self, path: str):
        self.net.load_checkpoint(path)
        self.net.to(self.device)
