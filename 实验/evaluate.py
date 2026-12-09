"""Single held-out comparison. Secondary cuts reuse the frozen predictions."""
from data import OUT, WORK, SEEDS, TAU, Panel
from metrics import ap, alarm_counts, alarm_list, evaluate
import numpy as np
import pandas as pd
from scipy.special import expit

p = Panel()
ids = p.ids("test")
j, zone = np.divmod(ids, p.nz)
value, y, prev = p.targets(ids)
old = p.r[j-1,zone]
onset = y & ~prev
DAYS = len(ids) // (24*p.nz)
new_day = onset.reshape(DAYS,-1).sum(1)
month = p.time.month[j].to_numpy()
models = list(pd.read_csv(OUT/"tab_locked.csv").model) + ["persist","day","week"]
locked = pd.read_csv(OUT/"deep_locked.csv")
models += [f"{r.variant}_{r.seed}" for r in locked.itertuples()]
summary, by_month, by_state, by_dist, thresholds, budgets, daily = [], [], [], [], [], [], []
normal_only = []
day_hits = {}
alarm_map = {}
scores = {}
group_names = ("stay_normal","onset","recovery","persistent")
groups = (~prev & ~y, onset, prev & ~y, prev & y)
for name in models:
    with np.load(WORK/f"{name}-test.npz") as pred:
        score = pred["score"]
        cont = pred["continuous"] if "continuous" in pred else None
    summary.append(dict(model=name, **evaluate(p, ids, score, cont)))
    main = alarm_list(score, p.nz)
    # A separate onset-only policy: remove regions already over threshold before
    # allocating the same daily quota. Never substitute its results into the main table.
    gate = alarm_list(np.where(prev, -np.inf, score), p.nz)
    assert not np.any(gate & prev)
    normal_only.append(dict(model=name, **alarm_counts(y, prev, gate)))
    day_hits[name] = (onset & main).reshape(DAYS,-1).sum(1)
    for day, hit in enumerate(day_hits[name]):
        daily.append(dict(model=name, date=p.time[j[day*24*p.nz]].date(), onsets=new_day[day], hits=hit,
                     false=(main & ~y)[day*24*p.nz:(day+1)*24*p.nz].sum()))
    for mm in np.unique(month):
        use = month == mm
        by_month.append(dict(model=name, month=mm, **evaluate(p,ids[use],score[use],
                                                             cont[use] if cont is not None else None)))
    for label, group in zip(group_names,groups):
        with_alert = (main & group).sum()
        by_state.append(dict(model=name, state=label, n=group.sum(), alerted=with_alert,
                           alerted_share=with_alert/group.sum(), mean_score=score[group].mean(),
                           mean_actual=value[group].mean(), mean_current=old[group].mean(),
                           mean_prediction=cont[group].mean() if cont is not None else np.nan,
                           predict_above=(cont[group]>=TAU).mean() if cont is not None else np.nan))
    for a,b in ((0.,.4),(.4,.6),(.6,.8)):
        use = (old>=a)&(old<b)&onset
        by_dist.append(dict(model=name, low=a, high=b, n=use.sum(), hit=main[use].sum(), recall=main[use].mean()))
    if name in ("persist","lrhist","lrl2","gb1","gb4","gbfull","A_17","B_17","C_17","D_17","X_17"):
        for tau in (.7,.8,.9):
            ahead, before = value>=tau, old>=tau
            thresholds.append(dict(model=name, tau=tau, group_ap=ap(ahead[~before],score[~before]),
                                   **alarm_counts(ahead,before,main)))
        for rate, hourly in ((.01,False),(.02,False),(.05,False),(.01,True)):
            mask = alarm_list(score,p.nz,rate,hourly)
            budgets.append(dict(model=name, budget=rate, hourly=hourly, **alarm_counts(y,prev,mask)))
    if name in ("persist","A_17","D_17"):
        scores[name] = (score, cont)
        alarm_map[name] = main

for filename, rows in (("test_metrics",summary),("test_month",by_month),("test_transitions",by_state),
                       ("test_distance",by_dist),("threshold_transfer",thresholds),("budget",budgets),
                       ("test_day",daily),("normal_only_policy",normal_only)):
    pd.DataFrame(rows).to_csv(OUT/f"{filename}.csv",index=False)

# Paired day blocks keep all hours and all zones together. The optional 7-day
# circular moving block is truncated to 59 days in each bootstrap replicate.
rng = np.random.default_rng(2408)
repeats = 5000
comparisons = []
for length in (1,7):
    start = rng.integers(0,DAYS,(repeats,int(np.ceil(DAYS/length))))
    draw = ((start[:,:,None]+np.arange(length))%DAYS).reshape(repeats,-1)[:,:DAYS]
    denom = new_day[draw].sum(1)
    for lhs,rhs in (("D_17","A_17"),("D_17","C_17"),("C_17","A_17"),("B_17","A_17"),
                    ("D_17","gbfull"),("D_17","gb1")):
        diff = day_hits[lhs]-day_hits[rhs]
        boot = 100*diff[draw].sum(1)/denom
        lo,hi = np.quantile(boot,[.025,.975])
        comparisons.append(dict(lhs=lhs,rhs=rhs,block=length,replicates=repeats,
                           delta_pp=100*diff.sum()/new_day.sum(),lo=lo,hi=hi))
pd.DataFrame(comparisons).to_csv(OUT/"paired_bootstrap.csv",index=False)

# Choose a case solely by its observed transition, independently of any model.
# Select the middle eligible onset in chronological/zone order, with 12 h on either side.
first, end = p.bounds["test"]
eligible = np.flatnonzero(onset & (old>=.4) & (old<.6) & (j>=first+12) & (j<end-12))
case = eligible[len(eligible)//2]
cj, cz = j[case], zone[case]
where = (np.arange(cj-12,cj+13)-first)*p.nz + cz
case_df = pd.DataFrame(dict(offset=np.arange(-12,13), time=p.time[j[where]], zone=p.zones[cz],
                         actual=value[where], persist=old[where], patch=scores["A_17"][1][where],
                         event_score=expit(scores["D_17"][0][where]), event_alert=alarm_map["D_17"][where]))
case_df.to_csv(OUT/"case.csv",index=False)
print(pd.DataFrame(summary)[["model","ap","onset_ap","hits","precision","mae","rmse"]].round(4).to_string(index=False))

