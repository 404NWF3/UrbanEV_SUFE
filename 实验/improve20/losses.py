"""Shared encoder plus the state (D00) and transition (D04) controls."""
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

    def forward(self, x, ctx):
        representation = self.encoder(x)
        output = {"event": self.event(representation)}
        if self.direction == 4:
            output["persistence"] = self.persistence(representation)
        return output


def build(i, panel):
    if i not in (0, 4):
        raise ValueError(f"Unknown objective {i}")
    return OnsetModel(i)


def event_bce(logit, target):
    return F.binary_cross_entropy_with_logits(
        logit, target.to(logit.dtype), pos_weight=logit.new_tensor(POS_WEIGHT))


def loss(i, output, x, ctx):
    logit = output["event"]
    if i == 0:
        return event_bce(logit, ctx["high"])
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


def score(i, output, x, ctx):
    logit = output["event"]
    if i == 4:
        # A region already high cannot meet the definition of a new event.
        # Keep all rows in the common daily list; all ineligible scores are 0.
        return torch.where(ctx["prev"].bool(), 0., torch.sigmoid(logit))
    return logit
