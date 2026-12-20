"""Past-only onset priors shared by D13 and the new neural branches."""
import numpy as np
import torch
from torch import nn

from .losses import OnsetModel, event_bce


def prior_features(panel):
    # At target j, counts have seen outcomes only up to and including j-1.
    nz = panel.nz
    zone_count = np.zeros(nz)
    zone_hits = np.zeros(nz)
    hour_count = np.zeros((24,nz))
    hour_hits = np.zeros_like(hour_count)
    week_count = np.zeros((168,nz))
    week_hits = np.zeros_like(week_count)
    recent = np.zeros(nz)
    last = np.full(nz,-168)
    out = np.zeros((*panel.r.shape,5),np.float32)
    for j in range(1,len(panel.time)):
        hour = panel.time[j].hour
        hw = 24*panel.time[j].dayofweek + hour
        pz = (zone_hits + 1) / (zone_count + 168)
        ph = (hour_hits[hour] + 24*pz) / (hour_count[hour] + 24)
        pw = (week_hits[hw] + 8*ph) / (week_count[hw] + 8)
        out[j] = np.column_stack((np.log(pz),np.log(ph),np.log(pw),np.log1p(recent),
                                  np.log1p(np.minimum(j-last,168)))) / 4
        risk = ~panel.state[j-1]
        hit = risk & panel.state[j]
        zone_count += risk; zone_hits += hit
        hour_count[hour] += risk; hour_hits[hour] += hit
        week_count[hw] += risk; week_hits[hw] += hit
        last[hit]=j
        recent = recent * (.5**(1/24)) + hit
    return out


class Extension(OnsetModel):
    def __init__(self, panel):
        super().__init__(1)
        self.register_buffer("priors", torch.from_numpy(prior_features(panel)), persistent=False)
        self.prior_head = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.prior_head[-1].weight)
        nn.init.zeros_(self.prior_head[-1].bias)

    def forward(self, x, ctx):
        output = super().forward(x, ctx)
        prior = self.priors[ctx["t"], ctx["zone"]]
        output["event"] = output["event"] + self.prior_head(prior).squeeze(-1)
        return output


def build(i, panel):
    if i != 13:
        raise ValueError(i)
    return Extension(panel)


def score(i, output, x, ctx):
    return output["event"]


def loss(i, output, x, ctx):
    return event_bce(output["event"], ctx["onset"])
