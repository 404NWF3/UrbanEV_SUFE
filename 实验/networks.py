"""Channel-independent one-hour versions of PatchTST and xPatch."""
import torch
from torch import nn


class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(24, 16)
        self.position = nn.Parameter(torch.empty(7, 16))
        nn.init.normal_(self.position, std=.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=16, nhead=2, dim_feedforward=32, dropout=.05,
            activation="gelu", batch_first=True)
        self.value = nn.Linear(7 * 16, 1)
        self.event = nn.Sequential(nn.Linear(7 * 16 + 3, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.constant_(self.event[-1].bias, -3.)

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        scale = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        tokens = ((x - mean) / scale).unfold(1, 24, 24)
        h = self.encoder(self.projection(tokens) + self.position).flatten(1)
        value = mean + scale * self.value(h)
        absolute = torch.cat((mean, scale, x[:, -1:]), dim=1)
        event = self.event(torch.cat((h, 5 * absolute), dim=1))
        return value[:, 0], event[:, 0]


class XPatch(nn.Module):
    """EMA + two streams. The trend bottleneck stays nonzero for horizon one."""
    def __init__(self):
        super().__init__()
        # Column j contains weights for the past observations used in EMA_j.
        step = torch.arange(168)
        delta = step[None, :] - step[:, None]
        ema = torch.where(delta >= 0, .3 * .7**delta.clamp_min(0), 0.)
        ema[0] = .7**step
        self.register_buffer("ema", ema)
        patches, length = 21, 8
        self.embed = nn.Sequential(nn.Linear(length, length**2), nn.GELU(), nn.BatchNorm1d(patches))
        self.local = nn.Sequential(nn.Conv1d(patches, patches, length, length, groups=patches),
                                   nn.GELU(), nn.BatchNorm1d(patches))
        self.skip = nn.Linear(length**2, length)
        self.mix = nn.Sequential(nn.Conv1d(patches, patches, 1), nn.GELU(), nn.BatchNorm1d(patches),
                                 nn.Flatten(), nn.Linear(patches*length, 2), nn.GELU(), nn.Linear(2, 1))
        self.trend = nn.Sequential(nn.Linear(168, 16), nn.AvgPool1d(2), nn.LayerNorm(8),
                                   nn.Linear(8, 4), nn.AvgPool1d(2), nn.LayerNorm(2), nn.Linear(2, 1))
        self.combine = nn.Linear(2, 1)

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        scale = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        normalized = (x - mean) / scale
        trend = normalized @ self.ema
        patches = self.embed((normalized - trend).unfold(1, 8, 8))
        seasonal_value = self.mix(self.local(patches) + self.skip(patches))
        value = self.combine(torch.cat((self.trend(trend), seasonal_value), dim=1))
        return (mean + scale * value)[:, 0], None

