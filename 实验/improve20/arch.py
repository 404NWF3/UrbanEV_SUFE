"""D07 temporal convolution and feature helpers used by neural_head."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from data import DATA
from .losses import EventHead, HistoryEncoder, event_bce


class CausalConv(nn.Module):
    """A left-padded residual convolution; outputs cannot see later blocks."""
    def __init__(self, width, dilation):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)

    def forward(self, sequence):
        # The causal kernel has only three taps. Treat their concatenation as
        # one dense matrix multiply; deterministic cuDNN dilated convolutions
        # can be slow for these short, narrow sequences.
        d = self.dilation
        length = sequence.shape[1]
        padded = F.pad(sequence, (0, 0, 2 * d, 0))
        taps = torch.cat((padded[:, :length], padded[:, d:d + length], sequence), dim=2)
        weights = self.conv.weight.permute(0, 2, 1).reshape(self.conv.out_channels, -1)
        return sequence + F.gelu(F.linear(taps, weights, self.conv.bias))


class TemporalConv(nn.Module):
    output_width = 16

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, self.output_width)
        self.blocks = nn.Sequential(*(CausalConv(self.output_width, d) for d in (1, 2, 4, 8, 16)))

    def forward(self, x, ctx):
        # 42 disjoint four-hour blocks. The final unit's 63-block receptive
        # field covers all available history; left padding fills the remainder.
        tokens = self.projection(x.reshape(-1, 42, 4))
        return self.blocks(tokens)[:, -1, :]


class GatedHistory(nn.Module):
    output_width = 16

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(4, self.output_width, batch_first=True)

    def forward(self, x, ctx):
        _, last = self.gru(x.reshape(-1, 42, 4))
        return last[0]


def neighbor_series(panel):
    """Capacity-weighted station coordinates; four other zones per target zone."""
    stations = pd.read_csv(DATA / "inf.csv")
    for coord in ("longitude", "latitude"):
        stations[coord] *= stations.charge_count
    sums = stations.groupby("TAZID")[["longitude", "latitude", "charge_count"]].sum().loc[panel.zones]
    centers = np.radians(sums[["longitude", "latitude"]].to_numpy() /
                         sums.charge_count.to_numpy()[:, None])
    lon, lat = centers.T
    # Great-circle separation. The Earth radius cancels in the local bandwidth ratio.
    dlon, dlat = lon[:, None] - lon, lat[:, None] - lat
    hav = np.sin(dlat/2)**2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(dlon/2)**2
    distances = 2 * np.arcsin(np.sqrt(np.clip(hav, 0., 1.)))
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :4]
    d = np.take_along_axis(distances, nearest, axis=1)
    weights = np.exp(-(d / np.maximum(d[:, -1:], 1e-12))**2)
    weights /= weights.sum(1, keepdims=True)
    # Aggregate each row independently. No data-derived edges or cross-time
    # smoothing; feature lookup below supplies only rows before the target.
    return np.einsum("tzk,zk->tz", panel.r[:, nearest], weights).astype(np.float32)


class AugmentedOnset(nn.Module):
    def __init__(self, i, panel):
        super().__init__()
        # Same constructor order and random draws as direction 01.
        self.encoder = HistoryEncoder()
        self.event = EventHead()
        self.branch = TemporalConv()
        self.correction = nn.Linear(self.branch.output_width, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, x, ctx):
        base = self.event(self.encoder(x))
        return base + self.correction(self.branch(x, ctx)).squeeze(-1)


def build(i, panel):
    if i != 7:
        raise ValueError(i)
    return AugmentedOnset(i, panel)


def loss(i, output, x, ctx):
    return event_bce(output, ctx["onset"])


def score(i, output, x, ctx):
    return output
