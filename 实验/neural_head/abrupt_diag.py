"""Describe abrupt-onset events (late jump from low previous level)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel

OUT = ROOT / "结果" / "neural_head" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    panel = Panel()
    rows = []
    for split in ("val", "rolling"):
        if split == "rolling":
            nov = panel.time.get_loc("2022-11-01 00:00")
            ids = np.arange(nov * panel.nz, panel.bounds["val"][1] * panel.nz)
        else:
            ids = panel.ids("val")
        t, z = np.divmod(ids, panel.nz)
        prev = panel.targets(ids)[2]
        _, high, _ = panel.targets(ids)
        onset = high & ~prev
        rprev = panel.r[t - 1, z]
        jump = panel.r[t, z] - panel.r[t - 1, z]
        hour = panel.time.hour.to_numpy()[t]
        dow = panel.time.dayofweek.to_numpy()[t]
        cap = panel.capacity[z]
        stations = panel.stations[z]
        ab = (rprev < .6) & (jump >= .3)
        for name, arr, bins, labels in [
            ("hour", hour, list(range(25)), [str(i) for i in range(24)]),
            ("cap", cap, [0, 15, 25, 40, 60, 100, 1e9],
             ["<=15", "16-25", "26-40", "41-60", "61-100", ">100"]),
            ("stations", stations, [0, 1, 2, 3, 1e9], ["0", "1", "2", ">=3"]),
        ]:
            b = np.digitize(arr, bins[1:-1], right=True)
            for i, lab in enumerate(labels):
                m = onset & (b == i)
                if m.sum() == 0:
                    continue
                rows.append(dict(split=split, stratum=name, label=lab, onsets=int(m.sum()),
                                 abrupt_rate=float(ab[m].mean()),
                                 jump_median=float(np.median(jump[m])),
                                 prev_median=float(np.median(rprev[m]))))
        day = t // 24
        hkey = day * 24 + hour
        onset_count_hour = pd.DataFrame({"k": hkey, "o": onset.astype(int)}).groupby("k")["o"].transform(
            "sum").to_numpy()
        for name, m in (("abrupt", onset & ab), ("nonabrupt", onset & ~ab)):
            rows.append(dict(split=split, stratum="simultaneity", label=name,
                             onsets=int(m.sum()),
                             abrupt_rate=float(onset_count_hour[m].mean()),
                             jump_median=float(np.median(onset_count_hour[m])),
                             prev_median=float((onset_count_hour[m] >= 5).mean())))
    pd.DataFrame(rows).to_csv(OUT / "abrupt_patterns.csv", index=False)
    df = pd.DataFrame(rows)
    print(df[df.stratum.isin(["hour"])].sort_values(["split", "onsets"], ascending=[True, False])
          .groupby("split").head(6).to_string(index=False))
    print(df[df.stratum.isin(["cap", "stations", "simultaneity"])].to_string(index=False))


if __name__ == "__main__":
    main()
