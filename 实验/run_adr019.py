"""Replay the ADR-019 offline ensemble, check the archived results and explain its alerts."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from data import Panel, RESULTS, SEEDS
from metrics import alarm_list
from neural_head import final_ensemble_latest as final
from neural_head.heads import MultiView
from neural_head.score_test import SPECS
from neural_head.train_head import BatchSource, predict


def score_checkpoints(panel, weights, runs):
    """Write the two score formats expected by the original ADR-019 entry point."""
    for name in ("lw02_ao", "conv_ao"):
        spec = SPECS[name].copy()
        source = BatchSource(panel, "cpu", prior_version=spec.pop("prior_version"))
        model = MultiView(prior_dim=source.prior_dim, **spec)
        tests = []
        for seed in SEEDS:
            path = weights / f"{name}_{seed}.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            validation = predict(model, source, panel.ids("val"))
            np.save(runs / f"{name}_{seed}_combined_val.npy", validation)
            tests.append(predict(model, source, panel.ids("test")))
        np.save(runs / f"{name}_ensemble_test.npy", np.mean(tests, axis=0))


def explain(panel, split, runs):
    ids = panel.ids(split)
    _, high, prev = panel.targets(ids)
    score = np.load(runs / f"neural_final_latest_{split}.npy")

    def rank(x):
        if x.shape != ids.shape or not np.isfinite(x).all():
            raise ValueError(f"Bad score array for {split}")
        return final.rank(np.where(prev, -1e20, x))

    # Independently reconstruct each additive term, including the mean of four ranks.
    terms = {"listwise": 0.5 * rank(final.ours(split, "lw02_ao")),
             "conv": 0.25 * rank(final.ours(split, "conv_ao"))}
    for name in final.OLD:
        raw = np.load(final.SCORES / split / f"{name}_ensemble.npy")
        terms[name] = 0.0625 * rank(raw)
    np.testing.assert_allclose(sum(terms.values()), score, atol=3e-7, rtol=0)
    mask = alarm_list(score, panel.nz)
    np.testing.assert_equal(mask.reshape(-1, 24 * panel.nz).sum(axis=1), 66)
    if (mask & prev).any():
        raise ValueError("An already-high region entered the alert list")
    # Include the first rejected candidate of day one to illustrate the cutoff.
    order = np.argsort(-score[:24 * panel.nz], kind="stable")
    idx = order[[0, 65, 66]]
    t, z = np.divmod(ids[idx], panel.nz)
    example = pd.DataFrame({"rank": [1, 66, 67], "target": panel.time[t], "zone": panel.zones[z],
                            "previous_rate": panel.r[t-1, z], "onset": (high & ~prev)[idx].astype(int),
                            "score": score[idx], **{k: v[idx] for k, v in terms.items()}})
    t, z = np.divmod(ids[mask], panel.nz)
    alerts = pd.DataFrame({"target": panel.time[t], "zone": panel.zones[z],
                           "previous_rate": panel.r[t-1, z], "onset": high[mask].astype(int),
                           "score": score[mask], **{k: v[mask] for k, v in terms.items()}})
    alerts["rank"] = alerts.groupby(alerts.target.dt.date).score.rank(method="first", ascending=False).astype(int)
    return alerts.sort_values(["target", "zone"]), mask, example


def paired_days(panel, selected):
    ids = panel.ids("test")
    _, high, prev = panel.targets(ids)
    onset = high & ~prev
    tree_scores = np.load(RESULTS / "基准/GB-Eplus_test.npy")
    tree = alarm_list(tree_scores, panel.nz)
    gated_tree = alarm_list(np.where(prev, -1e20, tree_scores), panel.nz)
    print("Enhanced LightGBM hits before/after gating:", int((tree & onset).sum()),
          int((gated_tree & onset).sum()))

    def daily(x):
        return x.reshape(-1, 24 * panel.nz).sum(axis=1)

    counts = pd.DataFrame({"date": panel.time[ids[::24 * panel.nz] // panel.nz].date,
                           "onsets": daily(onset), "ADR019": daily(selected & onset),
                           "GB-Eplus": daily(tree & onset), "both": daily(tree & selected & onset)})
    n = len(counts)
    rng = np.random.default_rng(2408)
    start = rng.integers(0, n, (5000, (n + 6) // 7))
    days = ((start[:, :, None] + np.arange(7)) % n).reshape(5000, -1)[:, :n]
    diff = (counts["ADR019"] - counts["GB-Eplus"]).to_numpy()
    boot = 100 * diff[days].sum(axis=1) / counts.onsets.to_numpy()[days].sum(axis=1)
    print("Test hits:", counts.sum(numeric_only=True).to_dict())
    print("Recall difference (percentage points), estimate and paired 7-day 95% interval:",
          np.round([100 * diff.sum() / onset.sum(), *np.quantile(boot, [.025, .975])], 3))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=RESULTS / "ADR019")
    parser.add_argument("--scores", type=Path, default=final.SCORES, help="Four prior score pairs")
    parser.add_argument("--compare", action="store_true",
                        help="Report differences from the archive when evaluating alternate inputs")
    parser.add_argument("--out", type=Path, help="New output directory. Defaults to a temporary folder.")
    args = parser.parse_args()
    torch.set_num_threads(8)
    panel = Panel()
    # Keep both the teammate's archived JSON and any local training runs untouched.
    out = args.out or Path(tempfile.mkdtemp(prefix="urbanev-adr019-"))
    if out.exists() and any(out.iterdir()):
        parser.error(f"Use an empty directory for --out: {out}")
    runs = out / "runs"
    runs.mkdir(parents=True)
    print(f"Results: {out.resolve()}", flush=True)
    score_checkpoints(panel, args.weights, runs)
    final.RUNS, final.OUT, final.SCORES = runs, out, args.scores
    final.main()
    diagnostics = []
    for split in ("val", "test"):
        alerts, mask, example = explain(panel, split, runs)
        alerts.to_csv(out / f"{split}_alerts.csv", index=False)
        if split == "test":
            example.to_csv(out / "cutoff_example.csv", index=False)
            paired_days(panel, mask).to_csv(out / "paired_days.csv", index=False)
        ids = panel.ids(split)
        _, high, prev = panel.targets(ids)
        t, z = np.divmod(ids, panel.nz)
        before = panel.r[t-1, z]
        abrupt = (before < .6) & (panel.r[t, z] - before >= .3)
        missed = high & ~prev & ~mask
        diagnostics.append(dict(split=split, alerts=mask.sum(), hits=high[mask].sum(),
                                misses=missed.sum(), abrupt_misses=(abrupt & missed).sum()))
    pd.DataFrame(diagnostics).to_csv(out / "diagnostics.csv", index=False)

    filename = "final_ensemble_latest.json"
    archived = json.loads((RESULTS / "neural_head" / filename).read_text())
    observed = json.loads((out / filename).read_text())
    discrepancies = []
    for ref, row in zip(archived, observed, strict=True):
        for field in ("split", "model", "hits", "onsets", "fp"):
            if row[field] != ref[field]:
                discrepancies.append((ref["split"], ref["model"], field, ref[field], row[field]))
        for field in ("onset_recall", "onset_ap", "precision"):
            if not np.isclose(row[field], ref[field], rtol=0, atol=5e-5):
                discrepancies.append((ref["split"], ref["model"], field, ref[field], row[field]))
    if discrepancies:
        print(pd.DataFrame(discrepancies, columns=["split", "model", "field", "archive", "replay"]))
        if not args.compare:
            raise ValueError("Replay differs from ADR-019. See the differences above.")
    else:
        print("All component and ensemble hit counts match ADR-019. AP tolerance: 0.00005.")


if __name__ == "__main__":
    main()
