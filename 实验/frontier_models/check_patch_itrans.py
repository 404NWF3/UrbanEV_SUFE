"""Compare a pinned unmodified author checkout with the bundled forecaster on CPU."""
import argparse
import importlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

from . import patch_itrans
from .fetch_patch_itrans import SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("PatchTST", "iTransformer"))
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    is_patch = args.name == "PatchTST"
    key = "official_patchtst" if is_patch else "official_itransformer"
    _, revision, prefix, _ = SOURCES[key]
    actual = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != revision:
        raise ValueError(f"Expected revision {revision}, got {actual}")
    sys.path.insert(0, str((args.checkout / prefix).resolve()))
    module = importlib.import_module("models.PatchTST" if is_patch else "model.iTransformer")

    torch.set_num_threads(1)
    torch.manual_seed(79)
    bundled = patch_itrans.build_patch_itrans(args.name).eval()
    # Instantiate the original class with precisely the config used for UrbanEV.
    alias = "PatchTST" if is_patch else "InvertedTransformer"
    with patch.object(patch_itrans, alias, module.Model):
        original = patch_itrans.build_patch_itrans(args.name).model.eval()
    original.load_state_dict(bundled.model.state_dict(), strict=True)
    with torch.inference_mode():
        for n in [1] if is_patch else [1, 275]:
            x = torch.rand((4, 168, n), generator=torch.Generator().manual_seed(123))
            x[0, :, 0] = 0.8
            reference = original(x) if is_patch else original(x, None, None, None)
            expected = reference[:, 0, 0] if n == 1 else reference[:, 0, :]
            result = bundled(x[:, :, 0] if n == 1 else x)
            torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)
            print(args.name, n, tuple(result.shape), (result - expected).abs().max().item())


if __name__ == "__main__":
    main()
