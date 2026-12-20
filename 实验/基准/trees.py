"""Full-panel tree controls for state prediction, gating and direct onset prediction."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import OUT, Panel
from metrics import evaluate
from tabular import NAMES, build, features, probability
from improve20.extensions import prior_features


def enriched_features(panel, ids, priors):
    t, z = np.divmod(ids, panel.nz)
    hour = panel.time.hour.to_numpy()[t]
    dow = panel.time.dayofweek.to_numpy()[t]
    columns = [features(panel, ids), z, hour, dow, priors[t, z]]
    names = [*NAMES, "region_category", "hour_integer", "dow_integer",
             "zone_risk", "zone_hour_risk", "zone_weekhour_risk", "recent_onsets", "since_last_onset"]
    for d in range(1, 7):
        lag = t - d*24
        columns.extend((panel.r[lag, z], panel.state[lag, z] & ~panel.state[lag-1, z]))
        names.extend((f"rate_lag{d}d", f"onset_lag{d}d"))
    return np.column_stack(columns).astype(np.float32, copy=False), names


def main():
    panel = Panel()
    priors = prior_features(panel)
    train = panel.ids("train")
    _, high, prev = panel.targets(train)
    x, names = enriched_features(panel, train, priors)
    models = {}
    for name in ("GB-H", "GB-E", "GB-Eplus"):
        model = build("gb", 31)
        if name == "GB-Eplus":
            model.fit(x, high & ~prev, feature_name=names,
                      categorical_feature=[names.index("region_category")])
        else:
            model.fit(x[:, :len(NAMES)], high if name == "GB-H" else high & ~prev)
        models[name] = model

    rows = []
    for split in ("val", "test"):
        ids = panel.ids(split)
        inputs, _ = enriched_features(panel, ids, priors)
        scores = {k: probability(m, inputs[:, :m.n_features_in_]).astype(np.float32)
                  for k, m in models.items()}
        scores["GB-H-gate"] = np.where(panel.targets(ids)[2], 0., scores["GB-H"])
        if split == "test":
            np.save(OUT / "GB-Eplus_test.npy", scores["GB-Eplus"])
        for name in ("GB-H", "GB-H-gate", "GB-E", "GB-Eplus"):
            rows.append(dict(split=split, model=name, **evaluate(panel, ids, scores[name])))
    columns = ["split", "model", "alerts", "tp", "fp", "hits", "onsets",
               "precision", "onset_recall", "onset_ap"]
    df = pd.DataFrame(rows)[columns]
    df.to_csv(OUT / "full_trees.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
