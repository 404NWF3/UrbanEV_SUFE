"""Multi-view neural heads with explicit temporal, spatial and prior branches."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from improve20.losses import EventHead, HistoryEncoder
from improve20.arch import GatedHistory, TemporalConv

POS_WEIGHT = 8.0


def event_bce(logit, target, weight=POS_WEIGHT, boost=1.0, boost_mask=None,
              neg_mask=None, neg_weight=1.0):
    if (boost != 1.0 and boost_mask is not None) or neg_mask is not None:
        pos_w = weight * (torch.where(boost_mask, boost, 1.0) if boost_mask is not None else 1.0)
        neg_w = torch.where(neg_mask, neg_weight, 1.0) if neg_mask is not None else torch.ones_like(logit)
        w = torch.where(target.bool(), pos_w, neg_w)
        return F.binary_cross_entropy_with_logits(logit, target.float(), weight=w)
    return F.binary_cross_entropy_with_logits(
        logit, target.float(), pos_weight=logit.new_tensor(weight))


class LocalBranch(nn.Module):
    def __init__(self, ctx_dim=0):
        super().__init__()
        self.encoder = HistoryEncoder()
        self.ctx_dim = ctx_dim
        if ctx_dim:
            self.head = nn.Sequential(nn.Linear(HistoryEncoder.output_dim + ctx_dim, 24),
                                      nn.GELU(), nn.Linear(24, 1))
            nn.init.constant_(self.head[-1].bias, -3.)
        else:
            self.head = EventHead()

    def forward(self, x, extra=None):
        rep = self.encoder(x)
        if self.ctx_dim and extra is not None:
            rep = torch.cat((rep, extra), dim=1)
        return self.head(rep).squeeze(-1)


class ConvBranch(nn.Module):
    """Causal dilated-convolution temporal branch (different temporal encoding from patches)."""

    def __init__(self):
        super().__init__()
        self.encoder = TemporalConv()
        self.head = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.constant_(self.head[-1].bias, -3.)

    def forward(self, x):
        return self.head(self.encoder(x, None)).squeeze(-1)


class GruBranch(nn.Module):
    """GRU temporal branch over 42 four-hour blocks."""

    def __init__(self):
        super().__init__()
        self.encoder = GatedHistory()
        self.head = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.constant_(self.head[-1].bias, -3.)

    def forward(self, x):
        return self.head(self.encoder(x, None)).squeeze(-1)


class SmallBranch(nn.Module):
    def __init__(self, in_dim, hidden=16, zero_last=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        if zero_last:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z).squeeze(-1)


class MultiView(nn.Module):
    """Local sequence plus optional calendar, neighbour and prior branches.

    Each branch outputs its own logit. The combined logit is a learned weighted
    sum of branch logits plus a bias; per-branch auxiliary losses keep every
    branch individually predictive.
    """

    def __init__(self, use_time=True, use_neigh=True, use_prior=True,
                 aux_weight=0.3, gate_combine=False, neigh_mask_below=None,
                 neigh_dim=48, aux_onset=False, prior_dim=5, local_ctx=False,
                 use_conv=False, main_onset=False, use_tab=False, tab_dim=30,
                 use_sys=False, sys_dim=16, abrupt_boost=1.0, hard_k=0, hard_weight=1.0,
                 use_gru=False, prior_hidden=16):
        super().__init__()
        self.use_time, self.use_neigh, self.use_prior = use_time, use_neigh, use_prior
        self.aux_weight = aux_weight
        self.gate_combine = gate_combine
        self.neigh_mask_below = neigh_mask_below
        self.aux_onset = aux_onset
        self.local_ctx = local_ctx
        self.use_conv = use_conv
        self.main_onset = main_onset
        self.use_tab = use_tab
        self.use_sys = use_sys
        self.abrupt_boost = abrupt_boost
        self.hard_k = hard_k
        self.hard_weight = hard_weight
        self.use_gru = use_gru
        self.local = LocalBranch(ctx_dim=7 if local_ctx else 0)
        self.names = ["local"]
        n = 1
        if use_conv:
            self.conv_head = ConvBranch()
            self.names.append("conv"); n += 1
        if use_gru:
            self.gru_head = GruBranch()
            self.names.append("gru"); n += 1
        if use_tab:
            self.tab_head = SmallBranch(tab_dim, hidden=32)
            self.names.append("tab"); n += 1
        if use_sys:
            self.sys_head = SmallBranch(sys_dim, hidden=24)
            self.names.append("sys"); n += 1
        if use_time:
            self.time_head = SmallBranch(5)
            self.names.append("time"); n += 1
        if use_neigh:
            self.neigh_head = SmallBranch(neigh_dim)
            self.names.append("neigh"); n += 1
        if use_prior:
            self.prior_head = SmallBranch(prior_dim, hidden=prior_hidden, zero_last=True)
            self.names.append("prior"); n += 1
        self.weights = nn.Parameter(torch.zeros(n))
        self.bias = nn.Parameter(torch.zeros(()))
        if gate_combine:
            # Context-gated branch weights: gate sees own last value, capacity,
            # and raw branch logits (momentary confidence).
            self.gate = nn.Sequential(nn.Linear(2 + n, 16), nn.GELU(), nn.Linear(16, n))

    def forward(self, x, time_f, neigh_f, prior_f, prev_r, log_cap, tab_f=None, sys_f=None):
        extra = None
        if self.local_ctx:
            extra = torch.cat((prev_r[:, None], log_cap[:, None], time_f), dim=1)
        logits = {"local": self.local(x, extra)}
        if self.use_conv:
            logits["conv"] = self.conv_head(x)
        if self.use_gru:
            logits["gru"] = self.gru_head(x)
        if self.use_tab:
            logits["tab"] = self.tab_head(tab_f)
        if self.use_sys:
            logits["sys"] = self.sys_head(sys_f)
        if self.use_time:
            logits["time"] = self.time_head(time_f)
        if self.use_neigh:
            logits["neigh"] = self.neigh_head(neigh_f)
        if self.use_prior:
            logits["prior"] = self.prior_head(prior_f)
        mat = torch.stack([logits[k] for k in self.names], dim=1)  # (B, H)
        if self.use_neigh and self.neigh_mask_below is not None:
            k = self.names.index("neigh")
            gate_mask = (prev_r < self.neigh_mask_below).float()
            mat = mat.clone()
            mat[:, k] = mat[:, k] * gate_mask
        if self.gate_combine:
            ctx = torch.stack((prev_r, log_cap), dim=1)
            gate_in = torch.cat((ctx, mat), dim=1)
            w = torch.softmax(self.gate(gate_in), dim=1)
            combined = (w * mat).sum(1) + self.bias
        else:
            w = F.softplus(self.weights)
            combined = (mat * w).sum(1) + self.bias
        return combined, logits, w

    def loss(self, combined, logits, high, onset=None, prev=None, prev_r=None):
        boost_mask = (prev_r < .6) if prev_r is not None else None
        neg_mask = None
        if self.hard_k > 0:
            with torch.no_grad():
                neg = ~high.bool()
                neg_mask = torch.zeros_like(neg)
                n_neg = int(neg.sum())
                k = min(self.hard_k, n_neg)
                if k > 0:
                    idx = neg.nonzero(as_tuple=False).squeeze(1)
                    top = idx[torch.topk(combined[idx], k).indices]
                    neg_mask[top] = True
        if self.main_onset and prev is not None:
            mask = ~prev
            main = (event_bce(combined[mask], high[mask], boost=self.abrupt_boost,
                              boost_mask=boost_mask[mask] if boost_mask is not None else None)
                    if mask.any() else combined.sum() * 0.)
        else:
            main = event_bce(combined, high, boost=self.abrupt_boost, boost_mask=boost_mask,
                             neg_mask=neg_mask, neg_weight=self.hard_weight)
        if self.aux_weight <= 0:
            return main
        aux = 0.0
        for name, logit in logits.items():
            if self.aux_onset and name in ("time", "prior", "neigh", "tab", "sys") and prev is not None:
                mask = ~prev
                if mask.any():
                    aux = aux + event_bce(logit[mask], high[mask], boost=self.abrupt_boost,
                                          boost_mask=boost_mask[mask] if boost_mask is not None else None)
            else:
                aux = aux + event_bce(logit, high, boost=self.abrupt_boost, boost_mask=boost_mask)
        return main + self.aux_weight * aux
