"""Compare unfused complex GRU predictions and gradients with native CPU nn.GRU."""
import argparse
import copy
import json
from pathlib import Path
import warnings

import torch
from torch import nn

from recipe import UnfusedComplexGRU, build


def check(a, b):
    if a is None or b is None:
        assert a is b
        return None
    differences = {}
    for component in (("real", "imag") if a.is_complex() else ("real",)):
        p, q = (getattr(a, component), getattr(b, component)) if a.is_complex() else (a, b)
        torch.testing.assert_close(p, q, atol=2e-5, rtol=2e-5)
        differences[component] = (p - q).abs().max().item()
    return differences


def compare_gradients(a, b):
    assert a.state_dict().keys() == b.state_dict().keys()
    return {name: check(p.grad, b.get_parameter(name).grad) for name, p in a.named_parameters()}


def audit():
    torch.manual_seed(194)
    # Explicitly exercise both time directions and nonzero complex hidden states.
    native = nn.GRU(9, 6, batch_first=True, bidirectional=True, dtype=torch.complex64)
    unfused = UnfusedComplexGRU(copy.deepcopy(native))
    x = torch.randn(7, 5, 9, dtype=torch.complex64).mul_(.15).requires_grad_()
    hx = torch.randn(2, 7, 6, dtype=torch.complex64).mul_(.15).requires_grad_()
    test_x, test_hx = x.detach().clone().requires_grad_(), hx.detach().clone().requires_grad_()
    seq, hid = native(x, hx)
    calc_seq, calc_hid = unfused(test_x, test_hx)
    # A real scalar objective with distinct complex cotangents for sequence and final output.
    weights, last = torch.randn_like(seq), torch.randn_like(hid)
    def objective(s, h):
        return ((s * weights).real.sum() + (h * last).imag.sum()) / x.size(0)
    objective(seq, hid).backward()
    objective(calc_seq, calc_hid).backward()
    cell = dict(sequence=check(seq, calc_seq), final_hidden=check(hid, calc_hid),
                input_gradient=check(x.grad, test_x.grad), initial_gradient=check(hx.grad, test_hx.grad),
                parameter_gradients=compare_gradients(native, unfused))

    # Check the actual 168 -> 1 FFT/GRU/projection/irfft path and original parameter names.
    model = build(22, None).eval()
    ref = copy.deepcopy(model).eval()
    branch = ref.network.ff_model[0]
    original = nn.GRU(85, 24, batch_first=True, bidirectional=True, dtype=torch.complex64)
    original.load_state_dict(branch.rnn.state_dict(), strict=True)
    branch.rnn = original
    source = torch.rand(32, 168, requires_grad=True)
    candidate = source.detach().clone().requires_grad_()
    target = torch.rand(32)
    ref_out, out = ref(source, {}), model(candidate, {})
    (ref_out - target).square().mean().backward()
    (out - target).square().mean().backward()
    forecast = dict(predictions=check(ref_out, out), input_gradient=check(source.grad, candidate.grad),
                    parameter_gradients=compare_gradients(ref, model))
    for i in (17, 18, 19, 20):
        assert not any(isinstance(m, UnfusedComplexGRU) for m in build(i, None).modules())
    return dict(torch=torch.__version__, device="cpu", atol=2e-5, rtol=2e-5,
                scope="R17-top1 only; same nn.GRU parameter objects/names and reverse-direction order",
                maximum_absolute_differences=dict(complex_cell=cell, full_forecast=forecast))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    out = cli.parse_args().out
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        results = audit()
    record = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if out:
        out.write_text(record)
    else:
        print(record)
