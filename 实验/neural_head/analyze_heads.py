"""Analyse validation performance, head complementarity and ensemble of head runs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate

RUNS = ROOT / "结果" / "neural_head" / "runs"
OUT = ROOT / "结果" / "neural_head"


def load(variant, seed, suffix="combined_val"):
    p = RUNS / f"{variant}_{seed}_{suffix}.npy"
    return np.load(p) if p.exists() else None


def main():
    panel = Panel()
    va = panel.ids("val")
    prev = panel.targets(va)[2]
    rows = []
    for variant in ("d00", "all", "gated", "local_prior", "ltp"):
        scores = []
        for seed in SEEDS:
            s = load(variant, seed)
            if s is None:
                continue
            scores.append(s)
            met = evaluate(panel, va, np.where(prev, -1e20, s))
            rows.append(dict(model=variant, seed=str(seed), **{k: met[k] for k in
                                                                 ("hits", "onset_ap", "precision", "recall")}))
        if len(scores) == len(SEEDS):
            ens = np.mean(scores, axis=0)
            met = evaluate(panel, va, np.where(prev, -1e20, ens))
            rows.append(dict(model=variant + "-ensemble", seed="ensemble", **{
                k: met[k] for k in ("hits", "onset_ap", "precision", "recall")}))
            np.save(OUT / f"{variant}_ensemble_val.npy", np.where(prev, -1e20, ens).astype(np.float32))
    # Existing published D00-gate ensemble as external reference.
    ref = np.load(ROOT / "结果" / "improve20" / "scores" / "val" / "D00-gate_ensemble.npy")
    met = evaluate(panel, va, ref)
    rows.append(dict(model="published D00-gate", seed="ensemble", **{
        k: met[k] for k in ("hits", "onset_ap", "precision", "recall")}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "validation_summary.csv", index=False)
    print(df.to_string(index=False))

    # Head-level diagnostics for the multi-view run (seed 43 example and ensemble).
    for seed in SEEDS:
        p = RUNS / f"all_{seed}_head_local_val.npy"
        if not p.exists():
            continue
        heads = {}
        for name in ("local", "time", "neigh", "prior"):
            f = RUNS / f"all_{seed}_head_{name}_val.npy"
            if f.exists():
                heads[name] = np.load(f)
        diag = []
        for name, s in heads.items():
            met = evaluate(panel, va, np.where(prev, -1e20, s))
            diag.append(dict(seed=str(seed), head=name, **{k: met[k] for k in
                                                            ("hits", "onset_ap", "precision")}))
        pd.DataFrame(diag).to_csv(OUT / f"heads_seed{seed}_val_metrics.csv", index=False)
        names = list(heads)
        corr = np.zeros((len(names), len(names)))
        normal = ~prev
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                corr[i, j] = spearmanr(heads[a][normal], heads[b][normal]).statistic
        pd.DataFrame(corr, index=names, columns=names).to_csv(OUT / f"heads_seed{seed}_spearman.csv")

    # Compare best multi-view ensemble vs retrained baseline over own-level bins.
    if (RUNS / "ltp_43_combined_val.npy").exists():
        all_scores = [load("ltp", s) for s in SEEDS]
        base_scores = [load("d00", s) for s in SEEDS]
        a_ens = np.where(prev, -1e20, np.mean(all_scores, axis=0))
        b_ens = np.where(prev, -1e20, np.mean(base_scores, axis=0))
        t, z = np.divmod(va, panel.nz)
        own = panel.r[t - 1, z]
        normal = ~prev
        bins = [0, .2, .4, .6, .8]
        rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (own >= lo) & (own < hi) & normal
            ids = va[m]
            _, high, prev_sub = panel.targets(ids)
            onset = high & ~prev_sub
            day = (ids // panel.nz) // 24
            for name, s in (("baseline", b_ens[m]), ("ltp", a_ens[m])):
                mask = np.zeros(len(ids), dtype=bool)
                for d in np.unique(day):
                    loc = np.flatnonzero(day == d)
                    k = max(1, int(np.floor(len(loc) * .01 + 1e-9)))
                    mask[loc[np.argsort(-s[loc], kind="stable")[:k]]] = True
                rows.append(dict(own_bin=f"[{lo},{hi})", model=name,
                                 hits=int((mask & onset).sum()),
                                 alerts=int(mask.sum()),
                                 onset_ap=float(__import__("sklearn.metrics", fromlist=["average_precision_score"])
                                                .average_precision_score(onset, s))))
        pd.DataFrame(rows).to_csv(OUT / "own_level_comparison.csv", index=False)


if __name__ == "__main__":
    main()
