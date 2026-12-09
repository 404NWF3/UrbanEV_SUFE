"""Add one architecture branch at a time to the shared onset model (direction 01)."""
import math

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


class DailyAnalogues(nn.Module):
    """Retrieve same-clock episodes by similarity to the latest observed trajectory."""
    output_width = 16

    def __init__(self):
        super().__init__()
        # Past targets t-24, ..., t-144 each have six preceding hours in x.
        centers = 168 - 24 * torch.arange(1, 7)
        self.register_buffer("centers", centers)
        self.register_buffer("prefix", centers[:, None] - torch.arange(6, 0, -1))
        self.project = nn.Sequential(nn.Linear(12, self.output_width), nn.GELU())

    def forward(self, x, ctx):
        latest = x[:, -6:]
        analog_prefixes = x[:, self.prefix]
        distance = (analog_prefixes - latest[:, None, :]).square().mean(-1)
        # Fixed similarity bandwidth of 0.10 occupancy units.
        weights = (-distance / (2 * .10**2)).softmax(dim=1)
        analog_values = x[:, self.centers]
        analog_prev = analog_prefixes[:, :, -1]
        analog_rise = analog_values - analog_prev
        past_onsets = ((analog_values >= .8) & (analog_prev < .8)).to(x.dtype)
        features = torch.stack((
            (weights * analog_values).sum(1), (weights * analog_rise).sum(1),
            (weights * past_onsets).sum(1), analog_values.mean(1),
            x[:, 0], weights.max(1).values,
        ), dim=1)
        return self.project(torch.cat((latest, features), dim=1))


class SeasonalResidual(nn.Module):
    """Project history onto fixed daily and weekly harmonics and encode the recent residual."""
    output_width = 16

    def __init__(self):
        super().__init__()
        times = torch.arange(-168, 0, dtype=torch.float32)
        # Fourier bins for week, half-week, and the first four daily harmonics.
        bins = torch.tensor([1, 2, 7, 14, 21, 28], dtype=torch.float32)
        phase = (2 * math.pi / 168) * times[:, None] * bins[None, :]
        self.register_buffer("basis", torch.cat((phase.cos(), phase.sin()), dim=1))
        self.project = nn.Sequential(nn.Linear(12 + 12 + 1, self.output_width), nn.GELU())

    def forward(self, x, ctx):
        level = x.mean(1, keepdim=True)
        coeff = ((x - level) @ self.basis) * (2. / 168)
        recent_fit = level + coeff @ self.basis[-12:].T
        # t=0 is the forecast origin in this basis, where all cosine terms are 1.
        seasonal_next = level + coeff[:, :6].sum(1, keepdim=True)
        return self.project(torch.cat((coeff, x[:, -12:] - recent_fit, seasonal_next), dim=1))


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


class SpatialNeighbors(nn.Module):
    output_width = 16

    def __init__(self, panel):
        super().__init__()
        self.register_buffer("series", torch.from_numpy(neighbor_series(panel)), persistent=False)
        self.register_buffer("lags", torch.arange(24, 0, -1))
        self.project = nn.Sequential(nn.Linear(48, self.output_width), nn.GELU())

    def forward(self, x, ctx):
        observed_times = ctx["t"][:, None] - self.lags
        neighbors = self.series[observed_times, ctx["zone"][:, None]]
        return self.project(torch.cat((neighbors, neighbors - x[:, -24:]), dim=1))


class IdentityEmbedding(nn.Module):
    output_width = 16

    def __init__(self, panel):
        super().__init__()
        self.zone = nn.Embedding(panel.nz, 12)
        self.clock = nn.Embedding(24, 6)
        self.weekday = nn.Embedding(7, 4)
        self.project = nn.Sequential(nn.Linear(12 + 6 + 4 + 3, self.output_width), nn.GELU())

    def forward(self, x, ctx):
        metadata = torch.stack((ctx["capacity"].log1p() / 5,
                                x[:, -1], x[:, -1] - x[:, -2]), dim=1)
        return self.project(torch.cat((self.zone(ctx["zone"]), self.clock(ctx["hour"]),
                                       self.weekday(ctx["dow"]), metadata), dim=1))


class AugmentedOnset(nn.Module):
    def __init__(self, i, panel):
        super().__init__()
        # Same constructor order and random draws as direction 01.
        self.encoder = HistoryEncoder()
        self.event = EventHead()
        constructors = {7: TemporalConv, 8: GatedHistory, 9: DailyAnalogues,
                        10: SeasonalResidual, 11: SpatialNeighbors, 12: IdentityEmbedding}
        self.branch = constructors[i](panel) if i in (11, 12) else constructors[i]()
        self.correction = nn.Linear(self.branch.output_width, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, x, ctx):
        base = self.event(self.encoder(x))
        return base + self.correction(self.branch(x, ctx)).squeeze(-1)


def build(i, panel):
    return AugmentedOnset(i, panel)


def loss(i, output, x, ctx):
    return event_bce(output, ctx["onset"])


def score(i, output, x, ctx):
    return output
