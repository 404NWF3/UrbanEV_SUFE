"""Historical sensitivity analysis ONLY. No outputs here are inputs to deployment."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import FOLDER, RESULTS, SPLITS, Panel, neural, percentile, summarize
from tree_exp.legacy_fusion import WEIGHT_TREE, gated


def main():
    torch.set_num_threads(8)
    p = Panel()
    rows = []
    for tag, fit in [("archive", "archive"), ("train", "dec")]:
        network = neural(p, FOLDER / tag, fit=fit, published=True)
        scores = {}
        for split in SPLITS:
            ids = p.ids(split)
            prev = p.targets(ids)[2]
            tree = np.load(RESULTS / "tree_exp" / f"high_{split}_ensemble.npy")
            scores[split] = np.where(prev, -1e20, [tree, network[split]])
            for rule in ("full_period", "frozen"):
                if rule == "full_period":
                    a, b = [gated(p, ids, x) for x in scores[split]]
                else:
                    a, b = [percentile(h, x) for h, x in zip(scores["val"], scores[split])]
                f = WEIGHT_TREE * a + (1 - WEIGHT_TREE) * b
                if tag == "archive" and rule == "full_period":
                    actual = np.load(RESULTS / "tree_exp" / f"final_fusion_{split}.npy")
                    print(split, "max |retrain-archive|", abs(actual - f).max())
                    assert summarize(p, ids, actual, "archive")[0]["hits"] == (
                        547 if split == "val" else 698
                    )
                for hourly in (False, True):
                    row, _ = summarize(p, ids, f, "fusion", hourly=hourly)
                    rows.append(dict(scale=tag, split=split, cdf=rule, **row))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(FOLDER / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
