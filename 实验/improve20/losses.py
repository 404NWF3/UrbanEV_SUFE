"""Rare-onset objectives on a shared compact PatchTST-style history encoder.

Numbers 00 and 01 change just the target. The remaining objectives are
paired against 01. Every score function accepts only prediction-time inputs.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


POS_WEIGHT = 8.0
ENCODED_DIM = 7 * 16 + 3


class HistoryEncoder(nn.Module):
    """The paper's seven daily patches plus absolute observed level and scale."""
    output_dim = ENCODED_DIM

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(24, 16)
        self.position = nn.Parameter(torch.empty(7, 16))
        nn.init.normal_(self.position, std=.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=16, nhead=2, dim_feedforward=32, dropout=.05,
            activation="gelu", batch_first=True)

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        scale = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        patches = ((x - mean) / scale).unfold(1, 24, 24)
        encoded = self.encoder(self.projection(patches) + self.position).flatten(1)
        levels = torch.cat((mean, scale, x[:, -1:]), dim=1)
        return torch.cat((encoded, 5 * levels), dim=1)


class EventHead(nn.Module):
    def __init__(self, in_features=ENCODED_DIM):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(in_features, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.constant_(self.layers[-1].bias, -3.)

    def forward(self, representation):
        return self.layers(representation).squeeze(-1)


class OnsetModel(nn.Module):
    def __init__(self, direction):
        super().__init__()
        self.direction = direction
        self.encoder = HistoryEncoder()
        self.event = EventHead()
        if direction == 4:
            self.persistence = EventHead()
        elif direction == 5:
            self.ordinal_level = nn.Linear(ENCODED_DIM, 1)
            self.threshold_gaps = nn.Parameter(torch.zeros(3))
        elif direction == 6:
            self.contrastive = nn.Sequential(nn.Linear(ENCODED_DIM, 32), nn.GELU(), nn.Linear(32, 16))

    def forward(self, x, ctx):
        representation = self.encoder(x)
        output = {"event": self.event(representation)}
        if self.direction == 4:
            output["persistence"] = self.persistence(representation)
        elif self.direction == 5:
            # Subtract strictly increasing offsets, so higher thresholds cannot
            # receive a larger predicted exceedance probability.
            gaps = F.softplus(self.threshold_gaps)
            shifts = torch.cat((gaps.new_zeros(1), gaps.cumsum(0)))
            output["ordinal"] = self.ordinal_level(representation) - shifts
        elif self.direction == 6:
            output["embedding"] = F.normalize(self.contrastive(representation), dim=1)
        return output


def build(i, panel):
    if i not in range(7):
        raise ValueError(f"Unknown objective {i}")
    return OnsetModel(i)


def event_bce(logit, target):
    return F.binary_cross_entropy_with_logits(
        logit, target.to(logit.dtype), pos_weight=logit.new_tensor(POS_WEIGHT))


def focal(logit, onset):
    label = onset.to(logit.dtype)
    bce = F.binary_cross_entropy_with_logits(logit, label, reduction="none")
    miss = -torch.expm1(-bce)
    weight = 1 + (POS_WEIGHT - 1) * label
    return (weight * miss.square() * bce).mean()


def head_ranking(logit, onset):
    negatives = logit[~onset]
    positives = logit[onset]
    if positives.numel() == 0 or negatives.numel() == 0:
        return logit.sum() * 0.
    k = max(1, math.ceil(.01 * negatives.numel()))
    hard = negatives.topk(k).values
    return F.softplus(hard.unsqueeze(0) - positives.unsqueeze(1)).mean()


def transition_contrast(embeddings, labels):
    """Same transition is positive; give each represented transition equal weight."""
    if labels.numel() < 2:
        return embeddings.sum() * 0.
    similarity = embeddings @ embeddings.T / .15
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    counts = positive.sum(dim=1)
    log_denom = similarity.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
    mean_pos = (similarity * positive).sum(dim=1) / counts.clamp_min(1)
    # Only anchors with at least one distinct same-transition example contribute.
    # Per-anchor weight 1/n_class makes sparse transitions visible.
    freq = counts + 1
    weights = (counts > 0).to(similarity.dtype) / freq
    return ((log_denom - mean_pos) * weights).sum() / weights.sum().clamp_min(1.)


def loss(i, output, x, ctx):
    logit = output["event"]
    onset = ctx["onset"].bool()
    if i == 0:
        return event_bce(logit, ctx["high"])
    if i == 2:
        return focal(logit, onset)
    if i == 4:
        prev = ctx["prev"].bool()
        high = ctx["high"].to(logit.dtype)
        onset_ce = F.binary_cross_entropy_with_logits(
            logit, high, pos_weight=logit.new_tensor(POS_WEIGHT), reduction="none")
        persistent_ce = F.binary_cross_entropy_with_logits(
            output["persistence"], high, reduction="none")
        normal_loss = (onset_ce * ~prev).sum() / (~prev).sum().clamp_min(1)
        persistent_loss = (persistent_ce * prev).sum() / prev.sum().clamp_min(1)
        return normal_loss + .10 * persistent_loss

    main = event_bce(logit, onset)
    if i == 3:
        return main + .25 * head_ranking(logit, onset)
    if i == 5:
        rate = ctx["rate"]
        ordinal = torch.stack((rate >= .6, rate >= .7, ctx["high"].bool(), rate >= .9), dim=1)
        return main + .25 * F.binary_cross_entropy_with_logits(
            output["ordinal"], ordinal.to(logit.dtype))
    if i == 6:
        labels = 2 * ctx["prev"].long() + ctx["high"].long()
        return main + .03 * transition_contrast(output["embedding"], labels)
    return main


def score(i, output, x, ctx):
    logit = output["event"]
    if i == 4:
        # A region already high cannot meet the definition of a new event.
        # Keep all rows in the common daily list; all ineligible scores are 0.
        return torch.where(ctx["prev"].bool(), 0., torch.sigmoid(logit))
    return logit
