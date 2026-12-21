"""Final locked integration: gated high-target tree ensemble + external-feature neural ensemble."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel
from metrics import evaluate

TREE = ROOT / "结果" / "tree_exp"
NEURAL = ROOT / "结果" / "neural_head" / "runs"
WEIGHT_TREE = 0.70


def rank(x):
    return rankdata(x).astype(np.float32) / len(x)


def gated(panel, ids, score):
    prev = panel.targets(ids)[2]
    return rank(np.where(prev, -1e20, score.astype(np.float32)))


def metrics(panel, ids, score):
    m = evaluate(panel, ids, score)
    return {k: float(m[k]) for k in ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")}


def main():
    panel = Panel()
    rows = []
    for split, tag in (("val", "val"), ("test", "test")):
        ids = panel.ids(split)
        ts = gated(panel, ids, np.load(TREE / f"high_{tag}_ensemble.npy"))
        ns = gated(panel, ids, np.load(NEURAL / f"lwep2_ao_ensemble_{tag}.npy"))
        fused = WEIGHT_TREE * ts + (1 - WEIGHT_TREE) * ns
        np.save(TREE / f"final_fusion_{tag}.npy", fused.astype(np.float32))
        for name, score in (("high_tree", ts), ("lwep2_neural", ns),
                            (f"fusion_tree{WEIGHT_TREE:.2f}_lwe{1-WEIGHT_TREE:.2f}", fused)):
            r = dict(split=split, model=name, **metrics(panel, ids, score))
            rows.append(r)
            print(split, name, {k: round(v, 4) for k, v in r.items() if k not in ("split", "model")})
    (TREE / "final_fusion.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
