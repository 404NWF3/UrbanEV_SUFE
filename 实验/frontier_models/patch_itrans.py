"""Single-hour occupancy forecasts using the authors' supervised model classes."""
from types import SimpleNamespace

from torch import nn

from .official_itransformer.model.iTransformer import Model as InvertedTransformer
from .official_patchtst.models.PatchTST import Model as PatchTST


class HourlyForecaster(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # A target-region minibatch is [B,T], a synchronous panel is [B,T,Z].
        single_region = x.ndim == 2
        if single_region:
            x = x.unsqueeze(-1)
        if x.ndim != 3 or x.shape[1] != 168:
            raise ValueError(f"Expected [batch,168] or [batch,168,regions], got {x.shape}")
        if isinstance(self.model, InvertedTransformer):
            output = self.model(x, None, None, None)
        else:
            output = self.model(x)
        values = output[:, 0, :]
        return values[:, 0] if single_region else values


def build_patch_itrans(name):
    """Return a randomly initialized, compact version of the pinned official model."""
    common = dict(seq_len=168, pred_len=1, e_layers=2, d_model=32,
                  n_heads=4, d_ff=64, dropout=0.1)
    if name == "PatchTST":
        config = SimpleNamespace(
            **common, enc_in=1, patch_len=16, stride=8, padding_patch="end",
            revin=True, affine=False, subtract_last=False, individual=False,
            decomposition=False, kernel_size=25, fc_dropout=0.05, head_dropout=0.0,
        )
        return HourlyForecaster(PatchTST(config))
    if name == "iTransformer":
        config = SimpleNamespace(
            **common, factor=5, embed="timeF", freq="h", use_norm=True,
            class_strategy="projection", activation="gelu", output_attention=False,
        )
        return HourlyForecaster(InvertedTransformer(config))
    raise ValueError(f"Unknown model {name!r}")
