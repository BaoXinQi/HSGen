"""The conditional 2D U-Net used by HSGen's four-second spectrogram model."""

import math

import torch
from torch import nn
from torch.nn import functional as F

N_FREQ = 97
N_TIME = 401
# Site, murmur presence, systolic timing, grade, shape. Zero denotes missing.
ATTR_SIZES = (5, 3, 5, 4, 5)


class ResBlock(nn.Module):
    """Inject a block-specific projection of the shared conditioning vector."""

    def __init__(self, ni: int, no: int, dim: int):
        super().__init__()
        self.a = nn.Sequential(
            nn.GroupNorm(8, ni), nn.SiLU(), nn.Conv2d(ni, no, 3, padding=1)
        )
        self.b = nn.Sequential(
            nn.GroupNorm(8, no), nn.SiLU(), nn.Conv2d(no, no, 3, padding=1)
        )
        self.proj = nn.Linear(dim, no)
        self.skip = nn.Conv2d(ni, no, 1) if ni != no else nn.Identity()

    def forward(self, x, embedding):
        y = self.a(x)
        y = y + self.proj(embedding).to(y.dtype)[:, :, None, None]
        return self.b(y) + self.skip(x)


class UNet(nn.Module):
    """Predict diffusion velocity on a 97 × 401 time-frequency grid.

    Inputs are the noisy spectrum (B, 1, 97, 401), diffusion time (B,),
    integer labels (B, 5), heart rate in beats/min (B,) and six local maps
    (B, 6, 97, 401). The final map is zero for the full-spectrum model.
    """

    def __init__(self):
        super().__init__()
        dim = 128
        self.cond = nn.ModuleList(
            nn.Embedding(n, dim, padding_idx=0) for n in ATTR_SIZES
        )
        self.time = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.hr = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.in_conv = nn.Conv2d(7, 24, 3, padding=1)
        self.down = nn.ModuleList([
            ResBlock(24, 24, dim),
            ResBlock(24, 48, dim),
            ResBlock(48, 72, dim),
        ])
        self.mid1 = ResBlock(72, 96, dim)
        self.mid2 = ResBlock(96, 96, dim)
        self.up = nn.ModuleList([
            ResBlock(96 + 72, 72, dim),
            ResBlock(72 + 48, 48, dim),
            ResBlock(48 + 24, 24, dim),
        ])
        self.final = nn.Sequential(
            nn.GroupNorm(8, 24), nn.SiLU(), nn.Conv2d(24, 1, 3, padding=1)
        )
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)
        self.register_buffer(
            "step_freq", (torch.arange(32) * (-math.log(10000) / 31)).exp()
        )

    def forward(self, x, t, attrs, hr, condition):
        angle = (t[:, None] * 1000.0) * self.step_freq
        e = self.time(torch.cat([angle.sin(), angle.cos()], dim=1))
        e = e + self.hr((hr[:, None] - 100.0) / 30.0)
        for i, emb in enumerate(self.cond):
            e = e + emb(attrs[:, i])

        h = torch.cat([x, condition], dim=1)
        # Pad to multiples of eight for three levels of 2 × 2 pooling.
        h = F.pad(h, (0, 7, 0, 7), mode="replicate")
        h = self.in_conv(h.contiguous(memory_format=torch.channels_last))
        skips = []
        for block in self.down:
            h = block(h, e)
            skips.append(h)
            h = F.avg_pool2d(h, 2)
        h = self.mid2(self.mid1(h, e), e)
        for block, skip in zip(self.up, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = block(torch.cat([h, skip], dim=1), e)
        return self.final(h)[:, :, :N_FREQ, :N_TIME]
