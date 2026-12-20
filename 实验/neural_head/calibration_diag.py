"""Cross-validated stratified recalibration diagnostics on validation scores."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate

RUNS = ROOT / "结果" / "neural_head" / "runs"
OUT = ROOT / "结果" / "neural_head" / "diagnostics"


def load(panel, split):
    if split == "rolling":
        nov = panel.time.get_loc("2022-11-01 00:00")
        dec = panel.time.get_loc("2022-12-01 00:00")
        ids = np.arange(nov * panel.nz, dec * panel.nz)
        ss = [np.load(RUNS / f"ltp_ao_{s}_nov_combined_val.npy")[:len(ids)] for s in SEEDS]
    else:
        ids = panel.ids("val")
        ss = [np.load(RUNS / f"ltp_ao_{s}_combined_val.npy") for s in SEEDS]
    raw = np.mean(ss, axis=0)
    prev = panel.targets(ids)[2]
    return ids, np.where(prev, -1e20, raw), prev


def stratum_ids(panel, ids, mode):
    t, z = np.divmod(ids, panel.nz)
    r = panel.r[t - 1, z]
    cap = panel.capacity[z]
    if mode == "prev4":
        return np.digitize(r, [.2, .4, .6], right=True)
    if mode == "cap3":
        return np.digitize(cap, [25, 60], right=True)
    if mode == "prev4_cap3":
        return np.digitize(r, [.2, .4, .6], right=True) * 3 + np.digitize(cap, [25, 60], right=True)
    if mode == "hour24":
        return panel.time.hour.to_numpy()[t]
    raise ValueError(mode)


def cv_recalibrate(panel, ids, score, prev, mode, method):
    t, z = np.divmod(ids, panel.nz)
    day = (t // 24)
    fold = day % 2
    _, high, _ = panel.targets(ids)
    y = (high & ~prev).astype(np.float32)
    strata = stratum_ids(panel, ids, mode)
    out = np.full(len(ids), -1e20, dtype=np.float32)
    normal = ~prev
    for f in (0, 1):
        train = normal & (fold != f)
        test = normal & (fold == f)
        for s in np.unique(strata):
            tr = train & (strata == s)
            te = test & (strata == s)
            if not tr.any() or not te.any():
                continue
            x = score[tr].reshape(-1, 1)
            if method == "iso":
                if y[tr].sum() < 5:
                    out[te] = score[te]
                    continue
                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(score[tr], y[tr])
                out[te] = iso.predict(score[te])
            elif method == "platt":
                if y[tr].sum() < 5:
                    out[te] = score[te]
                    continue
                lr = LogisticRegression(C=1e6, max_iter=1000)
                lr.fit(x, y[tr])
                out[te] = lr.decision_function(score[te].reshape(-1, 1))
            else:
                out[te] = score[te]
    return out


def main():
    panel = Panel()
    rows = []
    for split in ("val", "rolling"):
        ids, score, prev = load(panel, split)
        met = evaluate(panel, ids, score)
        rows.append(dict(split=split, model="raw", hits=met["hits"], onset_ap=met["onset_ap"],
                         precision=met["precision"], recall=met["onset_recall"]))
        # per-stratum onset AP of raw score
        t, z = np.divmod(ids, panel.nz)
        _, high, _ = panel.targets(ids)
        onset = high & ~prev
        rec = []
        for mode in ("prev4", "cap3"):
            st = stratum_ids(panel, ids, mode)
            for s in np.unique(st):
                m = (~prev) & (st == s)
                if m.sum() > 0 and onset[m].sum() > 0:
                    rec.append(dict(split=split, mode=mode, stratum=int(s), n=int(m.sum()),
                                    onsets=int(onset[m].sum()),
                                    onset_rate=float(onset[m].mean()),
                                    onset_ap=float(average_precision_score(onset[m], score[m]))))
        pd.DataFrame(rec).to_csv(OUT / f"{split}_stratum_onset_ap.csv", index=False)
        for mode in ("prev4", "cap3", "hour24", "prev4_cap3"):
            for method in ("iso", "platt"):
                cal = cv_recalibrate(panel, ids, score, prev, mode, method)
                met = evaluate(panel, ids, cal)
                rows.append(dict(split=split, model=f"{mode}-{method}", hits=met["hits"],
                                 onset_ap=met["onset_ap"], precision=met["precision"],
                                 recall=met["onset_recall"]))
                print(split, mode, method, int(met["hits"]), round(met["onset_ap"], 4),
                      round(met["precision"], 4), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "calibration_cv.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
