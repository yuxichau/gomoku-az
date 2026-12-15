"""The neural network: a small dilated residual conv net.

4 blocks x 96 channels with dilations (1, 2, 4) gives a full-board receptive
field at ~0.8M parameters, which is the measured sweet spot for this machine.

    input 4x15x15
      -> conv stem 96ch
      -> 4 residual blocks (dilation cycles 1,2,4)
      -> policy head: 1x1 conv -> 2ch -> linear -> 225 logits
      -> value head:  1x1 conv -> 1ch -> linear -> 128 -> tanh -> 1
      -> optional aux head: 2 binary logits (immediate win / immediate loss)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import BOARD, N


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class GoNet(nn.Module):
    def __init__(
        self,
        blocks: int = 4,
        channels: int = 96,
        dilations: list[int] | None = None,
        aux: bool = False,
        in_planes: int = 4,
    ) -> None:
        super().__init__()
        dilations = dilations or [1]
        self.aux = aux
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [ResBlock(channels, dilations[i % len(dilations)]) for i in range(blocks)]
        )
        # policy
        self.p_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * BOARD * BOARD, N)
        # value
        self.v_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(BOARD * BOARD, 128)
        self.v_fc2 = nn.Linear(128, 1)
        if aux:
            self.a_fc1 = nn.Linear(BOARD * BOARD, 64)
            self.a_fc2 = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        p = self.p_fc(self.p_bn(self.p_conv(x)).flatten(1))
        v = torch.tanh(self.v_fc2(F.relu(self.v_fc1(self.v_bn(self.v_conv(x)).flatten(1)))))
        if self.aux:
            a = self.a_fc2(F.relu(self.a_fc1(self.v_bn(self.v_conv(x)).flatten(1))))
            return p, v.squeeze(-1), a
        return p, v.squeeze(-1), None

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_net(net_cfg: dict) -> GoNet:
    return GoNet(
        blocks=net_cfg.get("blocks", 4),
        channels=net_cfg.get("channels", 96),
        dilations=net_cfg.get("dilations", [1]),
        aux=net_cfg.get("aux", False),
    )


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(
    out_dir: str | Path,
    net: GoNet,
    net_cfg: dict,
    meta: dict,
    extra_state: dict | None = None,
) -> Path:
    """Write model.pt + meta.json into ``out_dir``. Returns the directory."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    blob = {"state": net.state_dict(), "net_cfg": net_cfg}
    if extra_state:
        blob.update(extra_state)
    torch.save(blob, d / "model.pt")
    from .config import save_json

    save_json(meta, d / "meta.json")
    return d


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    """Load a checkpoint directory (or a model.pt file). Returns (net, net_cfg, meta)."""
    p = Path(path)
    if p.is_dir():
        model_path = p / "model.pt"
        meta_path = p / "meta.json"
    else:
        model_path = p
        meta_path = p.with_name("meta.json")
    blob = torch.load(model_path, map_location="cpu", weights_only=False)
    net_cfg = blob.get("net_cfg", {})
    net = build_net(net_cfg)
    net.load_state_dict(blob["state"])
    net.to(device)
    net.eval()
    meta = {}
    if meta_path.exists():
        from .config import read_json

        meta = read_json(meta_path)
    return net, net_cfg, meta
