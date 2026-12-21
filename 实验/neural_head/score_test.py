"""Score locked neural checkpoints on the test split (reporting only)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate
from neural_head.train_head import BatchSource
from neural_head.heads import MultiView

RUNS = ROOT / "结果" / "neural_head" / "runs"
OUT = ROOT / "结果" / "neural_head"

SPECS = {
    "d00": dict(use_time=False, use_neigh=False, use_prior=False, aux_onset=False, prior_version="v1", use_conv=False),
    "ltp": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=False, prior_version="v1", use_conv=False),
    "ltp_ao": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=True, prior_version="v1", use_conv=False),
    "lw02_ao": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=True, prior_version="v1", use_conv=False),
    "p2_ao": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=True, prior_version="v2", use_conv=False),
    "conv_ao": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=True, prior_version="v2", use_conv=True),
    "lwe_ao": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=True, prior_version="v1",
                   use_conv=False, use_ext=True),
    "lwep2_ao": dict(use_time=True, use_neigh=False, use_prior=True, aux_onset=True, prior_version="v2",
                     use_conv=False, use_ext=True),
}


@torch.inference_mode()
def score_model(panel, src, model, ids, chunk=8192):
    model.eval()
    out = []
    for first in range(0, len(ids), chunk):
        sel = ids[first:first + chunk]
        x, tf, nf, pf, tabf, sysf, pr, lc, _, _, _ = src.batch(sel)
        combined, _, _ = model(x, tf, nf, pf, pr, lc, tabf, sysf)
        out.append(combined.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    torch.set_num_threads(8)
    panel = Panel()
    ids = panel.ids("test")
    prev = panel.targets(ids)[2]
    sources = {}
    rows = []
    want = set(sys.argv[1:])
    for name, spec in SPECS.items():
        if want and name not in want:
            continue
        src = sources.setdefault((spec["prior_version"], spec.get("use_ext", False)),
                                 BatchSource(panel, "cpu", "v1", spec["prior_version"], False, False,
                                             spec.get("use_ext", False)))
        scores = []
        for seed in SEEDS:
            path = RUNS / f"{name}_{seed}.pt"
            if not path.exists():
                continue
            model = MultiView(aux_weight=0.3, prior_dim=src.prior_dim,
                              use_time=spec["use_time"], use_neigh=spec["use_neigh"],
                              use_prior=spec["use_prior"], aux_onset=spec["aux_onset"],
                              use_conv=spec["use_conv"])
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            s = score_model(panel, src, model, ids)
            gated = np.where(prev, -1e20, s)
            np.save(RUNS / f"{name}_{seed}_test.npy", gated.astype(np.float32))
            scores.append(s)
            met = evaluate(panel, ids, gated)
            rows.append(dict(model=name, seed=str(seed), **{k: met[k] for k in
                ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")}))
        if len(scores) == len(SEEDS):
            ens = np.where(prev, -1e20, np.mean(scores, axis=0))
            np.save(RUNS / f"{name}_ensemble_test.npy", ens.astype(np.float32))
            met = evaluate(panel, ids, ens)
            rows.append(dict(model=name + "-ensemble", seed="ensemble", **{k: met[k] for k in
                ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")}))
    out = OUT / "test_summary.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
