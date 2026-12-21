"""Rebuild the paper's lagged-price weights, including matched tree controls."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
if out.exists() and any(out.iterdir()):
    parser.error("Please use an empty directory")
out.mkdir(parents=True, exist_ok=True)


def train(script, *args):
    subprocess.run([sys.executable, ROOT / script, "--output-dir", out, *args], check=True)


for seed in ("17", "29", "43"):
    train(
        "neural_head/train_head.py",
        "--variant",
        "custom",
        "--time",
        "1",
        "--prior",
        "1",
        "--aux-onset",
        "--name",
        "lwep2_ao",
        "--prior-version",
        "v2",
        "--listwise-weight",
        "0.2",
        "--ext-head",
        "--seed",
        seed,
    )
    for name, groups in [
        ("high", "base,price,vol_dur2"),
        ("base", "base"),
        ("load", "base,vol_dur2"),
        ("onset", "base,price,vol_dur2"),
    ]:
        train(
            "tree_exp/train_tree_exp.py",
            "--split",
            "dec",
            "--target",
            "onset" if name == "onset" else "high",
            "--name",
            name + seed,
            "--groups",
            groups,
            "--trees",
            "300",
            "--leaves",
            "63",
            "--lr",
            "0.05",
            "--threads",
            "4",
            "--seed",
            seed,
            "--gating",
        )
