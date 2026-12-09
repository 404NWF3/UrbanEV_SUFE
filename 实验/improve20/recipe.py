"""One-hour, single-region adaptation of TimeRecipe's supervised forecasting model."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .recipe_source.unitsf import Model
else:
    from recipe_source.unitsf import Model


class UnfusedComplexGRU(nn.Module):
    """One-layer bidirectional GRU with the author's original complex parameters."""

    def __init__(self, gru):
        super().__init__()
        if not (gru.num_layers == 1 and gru.batch_first and gru.bidirectional and gru.bias):
            raise ValueError("Expected TimeRecipe's single-layer, batch-first bidirectional GRU with biases")
        self.hidden_size = gru.hidden_size
        for name, parameter in gru.named_parameters(recurse=False):
            self.register_parameter(name, parameter)

    def _direction(self, x, hidden, reverse):
        suffix = "_reverse" if reverse else ""
        input_weight = getattr(self, "weight_ih_l0" + suffix)
        input_bias = getattr(self, "bias_ih_l0" + suffix)
        recurrent_weight = getattr(self, "weight_hh_l0" + suffix)
        recurrent_bias = getattr(self, "bias_hh_l0" + suffix)
        input_gates = F.linear(x, input_weight, input_bias).unbind(dim=1)
        states = []
        for step in reversed(input_gates) if reverse else input_gates:
            x_reset, x_update, x_new = step.chunk(3, dim=-1)
            h_reset, h_update, h_new = F.linear(hidden, recurrent_weight, recurrent_bias).chunk(3, dim=-1)
            reset = torch.sigmoid(x_reset + h_reset)
            update = torch.sigmoid(x_update + h_update)
            candidate = torch.tanh(x_new + reset * h_new)
            hidden = candidate + update * (hidden - candidate)
            states.append(hidden)
        if reverse:
            states.reverse()
        return torch.stack(states, dim=1), hidden

    def forward(self, x, hx=None):
        if hx is None:
            hx = x.new_zeros(2, x.size(0), self.hidden_size)
        forward, forward_last = self._direction(x, hx[0], reverse=False)
        backward, backward_last = self._direction(x, hx[1], reverse=True)
        return torch.cat((forward, backward), dim=-1), torch.stack((forward_last, backward_last))


class Forecast(nn.Module):
    def __init__(self, options):
        super().__init__()
        args=SimpleNamespace(task_name="long_term_forecast",seq_len=168,pred_len=1,enc_in=1,
                             use_norm=bool(options["norm"]),use_decomp=bool(options["sd"]),
                             fusion=options["fusion"],emb_type=options["embed"],ff_type=options["ff"],
                             embed="timeF",dropout=.05,activation="gelu",d_model=24,e_layers=1,
                             d_ff=48,n_heads=1,factor=3,freq="h",patch_len=16,moving_avg=25)
        self.network=Model(args)
        # Neither cuDNN nor CUDA's native fused GRU cell accepts complex inputs.
        # Retain both directions' parameter objects and state-dict keys.
        if args.emb_type == "freq" and args.ff_type == "rnn":
            for branch in self.network.ff_model:
                branch.rnn = UnfusedComplexGRU(branch.rnn)
        # The authors' frequency head synthesizes the concatenated history+forecast.
        # At the odd total length 169, irfft's implicit even length would drop the final slot.
        if args.emb_type=="freq":
            for layer in self.network.emb:
                layer.output_length = args.seq_len + args.pred_len

    def forward(self,x,ctx):
        return self.network(x.unsqueeze(-1))[:,-1,0]


def build(i,panel):
    spec=json.loads((Path(__file__).parent/"recipe_spec.json").read_text())
    return Forecast(spec[str(i)])


def loss(i,output,x,ctx):
    return F.mse_loss(output,ctx["rate"].to(output.dtype))


def score(i,output,x,ctx):
    return output
