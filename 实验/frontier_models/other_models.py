"""Run the bundled DLinear, TimeMixer and Informer forecasting heads on one UrbanEV zone."""
from types import SimpleNamespace

import torch
from torch import nn

from .official.dlinear.DLinear import Model as DLinear
from .official.informer.model import Informer
from .official.timemixer.TimeMixer import Model as TimeMixer


class DLinearForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = DLinear(SimpleNamespace(seq_len=168, pred_len=1, individual=False, enc_in=1))

    def forward(self, history):
        return self.model(history.unsqueeze(-1))[:, 0, 0]


class TimeMixerForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TimeMixer(SimpleNamespace(
            task_name="short_term_forecast", seq_len=168, label_len=0, pred_len=1,
            enc_in=1, c_out=1, channel_independence=1, use_future_temporal_feature=False,
            d_model=8, d_ff=16, e_layers=1, dropout=.05, embed="timeF", freq="h",
            down_sampling_window=2, down_sampling_layers=2, down_sampling_method="avg",
            decomp_method="moving_avg", moving_avg=25, use_norm=1,
        ))

    def forward(self, history):
        return self.model(history.unsqueeze(-1), None, None, None)[:, 0, 0]


class _NoCalendar(nn.Module):
    def forward(self, marks):
        # Informer sums its value, relative position and calendar embeddings.
        return 0.0


class InformerForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_len = 24
        self.model = Informer(
            enc_in=1, dec_in=1, c_out=1, seq_len=168, label_len=self.label_len,
            out_len=1, factor=2, d_model=16, n_heads=2, e_layers=2, d_layers=1,
            d_ff=32, dropout=.05, attn="prob", activation="gelu", distil=True,
        )
        self.model.enc_embedding.temporal_embedding = _NoCalendar()
        self.model.dec_embedding.temporal_embedding = _NoCalendar()

    def forward(self, history):
        encoder = history.unsqueeze(-1)
        placeholder = torch.zeros_like(encoder[:, :1])
        decoder = torch.cat((encoder[:, -self.label_len:], placeholder), dim=1)
        if self.training:
            return self.model(encoder, None, decoder, None)[:, 0, 0]
        # The authors sample the key indices on CPU even in eval mode. Reuse one
        # draw for all validation/test batches without consuming the training RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1248)
            return self.model(encoder, None, decoder, None)[:, 0, 0]


def build_other(name):
    return {"DLinear": DLinearForecast, "TimeMixer": TimeMixerForecast,
            "Informer": InformerForecast}[name]()
