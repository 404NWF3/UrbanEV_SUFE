"""Online historical event priors, masked-history learning and soft event targets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .losses import OnsetModel, ENCODED_DIM, POS_WEIGHT, event_bce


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
    def __init__(self,i,panel):
        super().__init__(1)
        self.i = i
        if i==13:
            self.register_buffer("priors",torch.from_numpy(prior_features(panel)),persistent=False)
            self.prior_head = nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,1))
            nn.init.zeros_(self.prior_head[-1].weight); nn.init.zeros_(self.prior_head[-1].bias)
        if i==14:
            self.reconstruction = nn.Linear(ENCODED_DIM,24)

    def forward(self,x,ctx):
        output = super().forward(x,ctx)
        if self.i==13:
            prior = self.priors[ctx["t"],ctx["zone"]]
            output["event"] = output["event"] + self.prior_head(prior).squeeze(-1)
        if self.i==14 and self.training:
            patches = x.reshape(-1,7,24)
            k = torch.randint(7,(len(x),),device=x.device)
            mask = torch.arange(7,device=x.device)[None,:] == k[:,None]
            other = patches.masked_fill(mask[:,:,None],0.).sum((1,2))/(6*24)
            hidden = torch.where(mask[:,:,None],other[:,None,None],patches)
            output["reconstruction"] = self.reconstruction(self.encoder(hidden.flatten(1)))
            output["hidden_target"] = patches[torch.arange(len(x),device=x.device),k]
        return output


def build(i,panel):
    return Extension(i,panel)


def score(i,output,x,ctx):
    return output["event"]


def loss(i,output,x,ctx):
    hard = event_bce(output["event"],ctx["onset"])
    if i==14:
        return hard + .4*F.mse_loss(output["reconstruction"],output["hidden_target"])
    if i==16:
        p = ctx["teacher"]
        valid = p.isfinite()
        p = p.nan_to_num()
        # Undo the probability-scale mismatch induced by the hard loss's positive weight.
        target = POS_WEIGHT*p/(1+(POS_WEIGHT-1)*p)
        soft = F.binary_cross_entropy_with_logits(output["event"],target,reduction="none")
        return hard + .5*(valid*soft).sum()/valid.sum().clamp_min(1)
    return hard
