"""Failure-structure and allocation diagnostics for the current best neural model."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate

RUNS = ROOT / "结果" / "neural_head" / "runs"
OUT = ROOT / "结果" / "neural_head" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def load_split(panel, split):
    if split == "rolling":
        nov = panel.time.get_loc("2022-11-01 00:00")
        dec = panel.time.get_loc("2022-12-01 00:00")
        ids = np.arange(nov * panel.nz, dec * panel.nz)
        ss = [np.load(RUNS / f"ltp_ao_{s}_nov_combined_val.npy")[:len(ids)] for s in SEEDS]
        train_end = nov
    else:
        ids = panel.ids("val")
        ss = [np.load(RUNS / f"ltp_ao_{s}_combined_val.npy") for s in SEEDS]
        train_end = panel.bounds["val"][0]
    return ids, np.mean(ss, axis=0), train_end


def daily_rank(score, ids, nz):
    day = (ids // nz) // 24
    rank = np.empty(len(ids), dtype=np.int32)
    mask_top = np.zeros(len(ids), dtype=bool)
    for d in np.unique(day):
        loc = np.flatnonzero(day == d)
        order = loc[np.argsort(-score[loc], kind="stable")]
        rank[order] = np.arange(1, len(order) + 1)
        mask_top[order[:66]] = True
    return rank, mask_top


def main():
    panel = Panel()
    df_rows = []
    for split in ("val", "rolling"):
        ids, raw, train_end = load_split(panel, split)
        t, z = np.divmod(ids, panel.nz)
        prev = panel.targets(ids)[2]
        _, high, _ = panel.targets(ids)
        onset = high & ~prev
        score = np.where(prev, -1e20, raw)
        met = evaluate(panel, ids, score)
        rank, top = daily_rank(score, ids, panel.nz)
        r_prev = panel.r[t - 1, z]
        r_now = panel.r[t, z]
        jump = r_now - r_prev
        cap = panel.capacity[z]
        stations = panel.stations[z]
        hour = panel.time.hour.to_numpy()[t]
        dow = panel.time.dayofweek.to_numpy()[t]
        zone_onsets_train = np.zeros(panel.nz)
        tr_ids = np.arange(168 * panel.nz, train_end * panel.nz)
        tr_t, tr_z = np.divmod(tr_ids, panel.nz)
        tr_onset = panel.state[tr_t, tr_z] & ~panel.state[tr_t - 1, tr_z]
        np.add.at(zone_onsets_train, tr_z, tr_onset)
        hist = zone_onsets_train[z]
        city_hour_onsets = np.zeros(len(ids), dtype=np.int32)
        day_key = (ids // panel.nz) // 24
        for d in np.unique(day_key):
            loc = np.flatnonzero(day_key == d)
            for h in range(24):
                loc_h = loc[hour[loc] == h]
                if len(loc_h):
                    city_hour_onsets[loc_h] = int(onset[loc_h].sum())
        # onset-type categories
        abrupt = (r_prev < .6) & (jump >= .3)
        near = r_prev >= .6
        rows = dict(split=split, valid_n=int(len(ids)), onsets=int(onset.sum()),
                    hits=int((onset & top).sum()), alerts=int(top.sum()))
        df_rows.append(rows)
        # hit vs miss summary over true onsets
        recs = []
        for label, m in (("hit", onset & top), ("miss", onset & ~top)):
            d = dict(split=split, group=label, n=int(m.sum()))
            for name, arr in (("prev_r", r_prev), ("jump", jump), ("capacity", cap),
                              ("stations", stations), ("hist_onsets", hist),
                              ("city_hour_onsets", city_hour_onsets)):
                d[name + "_mean"] = float(np.mean(arr[m])) if m.any() else np.nan
                d[name + "_median"] = float(np.median(arr[m])) if m.any() else np.nan
            d["frac_prev_ge06"] = float(np.mean(r_prev[m] >= .6)) if m.any() else np.nan
            d["frac_prev_lt04"] = float(np.mean(r_prev[m] < .4)) if m.any() else np.nan
            d["frac_jump_ge03"] = float(np.mean(jump[m] >= .3)) if m.any() else np.nan
            d["frac_abrupt"] = float(np.mean(abrupt[m])) if m.any() else np.nan
            d["frac_single_station"] = float(np.mean(stations[m] == 1)) if m.any() else np.nan
            recs.append(d)
        pd.DataFrame(recs).to_csv(OUT / f"{split}_hit_miss_summary.csv", index=False)

        # Rank distribution of missed onsets
        miss = onset & ~top
        rb = [0, 66, 132, 264, 528, 1320, len(ids)]
        rows = []
        for lo, hi in zip(rb[:-1], rb[1:]):
            m = miss & (rank > lo) & (rank <= hi)
            rows.append(dict(split=split, rank_lo=lo, rank_hi=hi, missed=int(m.sum())))
        pd.DataFrame(rows).to_csv(OUT / f"{split}_miss_rank_buckets.csv", index=False)

        # Performance by strata over onsets and alerts
        def strata_table(name, values, bins, labels):
            rows = []
            bucket = np.digitize(values, bins[1:-1], right=True)
            for i, lab in enumerate(labels):
                bm = bucket == i
                ev = onset & bm
                al = top & bm
                rows.append(dict(split=split, stratum=name, label=lab, rows=int(bm.sum()),
                                 onsets=int(ev.sum()), hits=int((ev & top).sum()),
                                 recall=float((ev & top).sum() / max(ev.sum(), 1)),
                                 alerts=int(al.sum()), alert_share=float(al.sum() / top.sum()),
                                 onset_share=float(ev.sum() / onset.sum()),
                                 alert_precision=float((al & ev).sum() / max(al.sum(), 1)),
                                 frac_abrupt=float(np.mean(abrupt[bm])) if bm.any() else np.nan))
            return rows
        strat = []
        strat += strata_table("prev_r", r_prev, [0, .2, .4, .6, .8],
                              ["[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)"])
        strat += strata_table("jump", jump, [-1, .1, .2, .3, 1],
                              ["<.1", ".1-.2", ".2-.3", ">=.3"])
        strat += strata_table("capacity", cap, [0, 15, 25, 40, 60, 100, 1e9],
                              ["<=15", "16-25", "26-40", "41-60", "61-100", ">100"])
        strat += strata_table("hour", hour, list(range(0, 25)), [str(h) for h in range(24)])
        strat += strata_table("single_station", stations, [0, 1, 2, 1e9], ["0", "1", ">=2"])
        pd.DataFrame(strat).to_csv(OUT / f"{split}_strata.csv", index=False)

        # Score decile calibration (gated score treated as ranking score only)
        all_rows = ~prev
        dec = pd.qcut(raw[all_rows], 10, labels=False, duplicates="drop")
        rows = []
        for b in np.unique(dec):
            m = np.flatnonzero(all_rows)[dec == b]
            rows.append(dict(split=split, decile=int(b), n=len(m),
                             mean_score=float(raw[m].mean()),
                             onset_rate=float(onset[m].mean()),
                             mean_prev_r=float(r_prev[m].mean())))
        pd.DataFrame(rows).to_csv(OUT / f"{split}_score_deciles.csv", index=False)
        print(split, met["hits"], met["onsets"], met["onset_ap"], met["precision"], flush=True)
        print(pd.DataFrame(recs)[["group", "n", "frac_prev_ge06", "frac_abrupt",
                                  "frac_jump_ge03", "frac_single_station", "capacity_median"]].to_string(index=False))


if __name__ == "__main__":
    main()
