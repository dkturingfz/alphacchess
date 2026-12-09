"""Policy/value network for the Rust engine (PyTorch), Lc0-style.

* input: ``planes`` [N, 15, 10, 9] (v1_15planes) + an internal all-ones plane (board edges)
* body: residual tower of 3x3 conv blocks with squeeze-and-excitation (scale + bias)
* policy: attention head. Every square gets a "from" query and a "to" key; their scaled
  dot products form a [90, 90] matrix whose flattening is exactly the v1_8100_from_to
  action index ``from * 90 + to`` (square = row * 9 + col, as in the encoder).
* value: WDL logits for the side to move.

The ONNX export (``export_onnx``) follows docs/nn_model_contract.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from alphacchess.versions import VERSION_METADATA

NUM_SQUARES = 90
NUM_ACTIONS = NUM_SQUARES * NUM_SQUARES
IN_PLANES = 15


@dataclass(frozen=True)
class NetConfig:
    blocks: int = 10
    filters: int = 128
    se_ratio: int = 4
    policy_dim: int = 64
    value_channels: int = 32
    value_hidden: int = 128

    @staticmethod
    def parse(spec: str) -> "NetConfig":
        """``"<blocks>x<filters>"``, e.g. ``"10x128"``."""
        b, f = spec.lower().split("x")
        return NetConfig(blocks=int(b), filters=int(f))

    def tag(self) -> str:
        return f"{self.blocks}x{self.filters}"


class SEResBlock(nn.Module):
    def __init__(self, c: int, se_ratio: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.se1 = nn.Linear(c, max(c // se_ratio, 8))
        self.se2 = nn.Linear(max(c // se_ratio, 8), 2 * c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        s = self.se2(F.relu(self.se1(y.mean(dim=(2, 3)))))
        w, b = s.chunk(2, dim=1)
        y = y * torch.sigmoid(w)[:, :, None, None] + b[:, :, None, None]
        return F.relu(x + y)


class XqNet(nn.Module):
    def __init__(self, cfg: NetConfig = NetConfig()):
        super().__init__()
        self.cfg = cfg
        c = cfg.filters
        self.stem = nn.Sequential(nn.Conv2d(IN_PLANES + 1, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.tower = nn.Sequential(*[SEResBlock(c, cfg.se_ratio) for _ in range(cfg.blocks)])
        # attention policy
        self.pol_embed = nn.Linear(c, c)
        self.pol_q = nn.Linear(c, cfg.policy_dim)
        self.pol_k = nn.Linear(c, cfg.policy_dim)
        # WDL value
        self.val_conv = nn.Sequential(nn.Conv2d(c, cfg.value_channels, 1, bias=False), nn.BatchNorm2d(cfg.value_channels), nn.ReLU())
        self.val_fc1 = nn.Linear(cfg.value_channels * NUM_SQUARES, cfg.value_hidden)
        self.val_fc2 = nn.Linear(cfg.value_hidden, 3)

    def forward(self, planes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ones = torch.ones_like(planes[:, :1])
        x = self.tower(self.stem(torch.cat([planes, ones], dim=1)))
        n = x.shape[0]
        tokens = x.flatten(2).transpose(1, 2)  # [N, 90, C], square = row * 9 + col
        e = F.relu(self.pol_embed(tokens))
        q, k = self.pol_q(e), self.pol_k(e)
        policy = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.cfg.policy_dim)  # [N, from, to]
        policy = policy.reshape(n, NUM_ACTIONS)
        v = self.val_conv(x).flatten(1)
        wdl = self.val_fc2(F.relu(self.val_fc1(v)))
        return policy, wdl


def masked_policy_log_softmax(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.float().masked_fill(~legal, -1e9), dim=1)


def losses(policy_logits, wdl_logits, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Soft-target cross entropies (float32), plus diagnostics."""
    logp = masked_policy_log_softmax(policy_logits, batch["legal_mask"])
    tgt = batch["policy"]
    policy_ce = -(tgt * logp).sum(1).mean()
    policy_ent = -(tgt * torch.log(tgt.clamp_min(1e-12))).sum(1).mean()
    wdl_logp = F.log_softmax(wdl_logits.float(), dim=1)
    value_ce = -(batch["wdl"] * wdl_logp).sum(1).mean()
    with torch.no_grad():
        top1 = (logp.argmax(1) == tgt.argmax(1)).float().mean()
        p = wdl_logp.exp()
        value_mse = ((p[:, 0] - p[:, 2]) - (batch["wdl"][:, 0] - batch["wdl"][:, 2])).pow(2).mean()
    return {
        "policy_ce": policy_ce,
        "policy_kl": policy_ce - policy_ent,
        "value_ce": value_ce,
        "policy_top1": top1,
        "value_mse": value_mse,
    }


class _Fp16Io(nn.Module):
    """Runs a half-precision copy of the net behind float32 inputs/outputs (same model contract)."""

    def __init__(self, net: XqNet):
        super().__init__()
        self.net = net.half()

    def forward(self, planes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        policy, wdl = self.net(planes.half())
        return policy.float(), wdl.float()


def export_onnx(
    model: XqNet, path: str, extra_metadata: Dict[str, str] | None = None, opset: int = 17, fp16: bool = False
) -> None:
    """Export per docs/nn_model_contract.md (input ``planes``; outputs ``policy_logits``, ``wdl``).

    ``fp16`` stores weights and computes in half precision; inputs/outputs stay float32, so the
    file is a drop-in replacement (metadata ``precision`` = ``fp16``).
    """
    import copy

    import onnx

    model = model.eval().cpu()
    cfg = model.cfg
    dummy = torch.zeros(2, IN_PLANES, 10, 9)
    net: nn.Module = _Fp16Io(copy.deepcopy(model)) if fp16 else model
    torch.onnx.export(
        net,
        (dummy,),
        path,
        input_names=["planes"],
        output_names=["policy_logits", "wdl"],
        dynamic_axes={"planes": {0: "N"}, "policy_logits": {0: "N"}, "wdl": {0: "N"}},
        opset_version=opset,
        dynamo=False,
    )
    m = onnx.load(path)
    meta = {
        **VERSION_METADATA,
        "net": cfg.tag(),
        "net_config": str(asdict(cfg)),
        "precision": "fp16" if fp16 else "fp32",
        **(extra_metadata or {}),
    }
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.checker.check_model(m)
    onnx.save(m, path)
