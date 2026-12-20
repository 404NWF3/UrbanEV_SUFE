"""Single held-out comparison. Secondary cuts reuse the frozen predictions."""
from data import OUT, WORK, TAU, Panel
from metrics import ap, alarm_counts, alarm_list, evaluate
import numpy as np
import pandas as pd

p = Panel()
ids = p.ids("test")
j, zone = np.divmod(ids, p.nz)
value, y, prev = p.targets(ids)
old = p.r[j-1,zone]
onset = y & ~prev
models = list(pd.read_csv(OUT/"tab_locked.csv").model) + ["persist","day","week"]
locked = pd.read_csv(OUT/"deep_locked.csv")
models += [f"{r.variant}_{r.seed}" for r in locked.itertuples()]
summary, by_state, by_dist, thresholds, budgets, normal_only = [], [], [], [], [], []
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

for filename, rows in (("test_metrics",summary),("test_transitions",by_state),
                       ("test_distance",by_dist),("threshold_transfer",thresholds),
                       ("budget",budgets),("normal_only_policy",normal_only)):
    pd.DataFrame(rows).to_csv(OUT/f"{filename}.csv",index=False)

print(pd.DataFrame(summary)[["model","ap","onset_ap","hits","precision","mae","rmse"]].round(4).to_string(index=False))
