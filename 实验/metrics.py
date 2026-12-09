"""Metrics use the same budgeted alarm list for both types of positive hours."""
import numpy as np
from sklearn.metrics import average_precision_score


def ap(y, score):
    return float(average_precision_score(y, score)) if np.any(y) else np.nan


def alarm_list(score, nz, fraction=.01, hourly=False):
    matrix = np.asarray(score).reshape(-1, 24, nz)
    # C-order follows target hour, then ascending numeric zone ID, including at ties.
    flat = matrix.reshape(len(matrix), -1)
    mask = np.zeros_like(flat, dtype=bool)
    if hourly:
        mask = mask.reshape(-1, 24, nz)
        order = np.argsort(-matrix, axis=2, kind="stable")
        for hour in range(24):
            k = 2 if hour % 4 == 0 else 3
            np.put_along_axis(mask[:, hour, :], order[:, hour, :k], True, axis=1)
    else:
        k = int(np.floor(flat.shape[1] * fraction + 1e-9))
        order = np.argsort(-flat, axis=1, kind="stable")[:, :k]
        np.put_along_axis(mask, order, True, axis=1)
    return mask.ravel()


def alarm_counts(y, prev, mask):
    onset = y & ~prev
    hit = int(np.sum(mask & y))
    new_hit = int(np.sum(mask & onset))
    false = int(mask.sum()) - hit
    return {"alerts": int(mask.sum()), "tp": hit, "fp": false, "hits": new_hit,
            "onsets": int(onset.sum()), "precision": hit / mask.sum(),
            "recall": hit / y.sum(), "onset_recall": new_hit / onset.sum()}


def evaluate(panel, ids, score, continuous=None, fraction=.01, hourly=False):
    target, y, prev = panel.targets(ids)
    assert len(score) == len(ids) and np.isfinite(score).all()
    assert ids[0] % (24 * panel.nz) == 0 and np.all(np.diff(ids) == 1)
    row = alarm_counts(y, prev, alarm_list(score, panel.nz, fraction, hourly))
    row["ap"] = ap(y, score)
    row["onset_ap"] = ap(y[~prev], score[~prev])
    row["fp_zone_day"] = row["fp"] / (len(ids) / 24)
    if continuous is not None:
        err = continuous - target
        row.update(mae=float(abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))))
    return row

