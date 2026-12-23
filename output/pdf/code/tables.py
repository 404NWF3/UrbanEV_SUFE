"""Make a compact table of the retained references and check all four manuscript tables."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "evidence"


def load(stem):
    return pd.read_csv(DATA / (stem + ".csv"))


tex = (BASE / "首次越线预警.tex").read_text()
tabs = re.findall(r"\\begin\{tabular\*\}(.+?)\\end\{tabular\*\}", tex, re.DOTALL)


def parse(tab):
    val = []
    for line in tabs[tab].splitlines():
        if "multicolumn" in line or "&" not in line or not re.search(r"&\s*(?:\\textbf\{)?\d", line):
            continue
        cells = (
            line.replace("\\,", "")
            .replace("\\textbf{", "")
            .replace("}", "")
            .replace("\\\\", "")
            .split("&")
        )
        val.append([item.strip() for item in cells[1:]])
    return val


def confirm(tab, expected):
    actual = parse(tab)
    assert len(expected) == len(actual), (tab + 1, len(expected), len(actual))
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert a == b, (tab + 1, i, a, b)
    print(f"Table {tab + 1}: {len(expected)} data rows checked")


fmt = lambda a: f"{a:.4f}"
pct = lambda a: f"{a * 100:.2f}"
cnt = lambda a: str(int(a))
confirm(
    0,
    [
        [cnt(v) for v in (s.n, s.n00, s.n01, s.n10, s.n11)] + [fmt(s.corr)]
        for s in load("splits").itertuples()
    ],
)
rows = []
for i, x in enumerate(load("sample").iloc[:13].itertuples()):
    count = lambda a, i=i: f"{a:.1f}" if 6 <= i <= 11 else cnt(a)
    rows.append(
        [
            "—" if np.isnan(x.rmse) else fmt(x.rmse),
            fmt(x.ap),
            pct(x.precision),
            count(x.fp),
            count(x.hits),
            pct(x.onset_recall),
            fmt(x.onset_ap),
        ]
    )
confirm(1, rows)
m = load("fusion/metrics")


def row(d, key, hourly=False, split="test"):
    pick = d[(d.model == key) & (d.hourly == hourly) & (d.split == split)]
    assert len(pick) == 1
    return pick.iloc[0]


expected = []
for key in ["old", "base", "load", "onset", "high", "neural", "fusion"]:
    t = row(m, key)
    expected.append(
        [
            cnt(row(m, key, split="val").hits),
            cnt(t.hits),
            pct(t.recall),
            pct(t.precision),
            fmt(t.ap),
            cnt(t.fp),
            cnt(row(m, key, True).hits),
        ]
    )
confirm(2, expected)
audit = load("fusion_sensitivity")
checks = []
for scale, cdf in [
    ("archive", "full_period"),
    ("train", "full_period"),
    ("train", "frozen"),
    ("lag", "frozen"),
]:
    section = m if scale == "lag" else audit[(audit.scale == scale) & (audit.cdf == cdf)]
    checks.append(
        [
            cnt(row(section, "fusion").hits),
            cnt(row(section, "fusion", True).hits),
            fmt(row(section, "fusion").ap),
        ]
    )
assert [r[-3:] for r in parse(3)] == checks
print("Table 4: 4 sensitivity rows checked")
for split, n in [("val", 31), ("test", 59)]:
    t = load("fusion/" + split + "_top67")
    assert len(t) == n * 67 and np.array_equal(t["rank"], np.tile(np.arange(1, 68), n))
    assert (t.before < 0.8).all() and (t.onset == (t.actual >= 0.8)).all()
    assert (np.diff(t.score.to_numpy().reshape(-1, 67), axis=1) <= 0).all()
    np.testing.assert_allclose(t.tree_part + t.neural_part, t.score, atol=1e-12, rtol=0)
    assert t[t["rank"] <= 66].onset.sum() == row(m, "fusion", split=split).hits
    print(split, "weighted scores, ranks, eligibility and hits checked")
events = load("fusion/events")
daily = load("fusion/daily")
assert len(events) == 993 and len(daily) == 59
for item in m[m.split == "test"].itertuples():
    key = item.model + ("_hourly" if item.hourly else "")
    assert events[key].sum() == daily[key].sum() == item.hits
print("Reconciled all 993 events with 59 daily rows and 14 model/policy totals")
keys = list(dict.fromkeys(k for seg in re.findall(r"\\cite\{([^}]+)\}", tex) for k in seg.split(",")))
assert keys == re.findall(r"\\bibitem\{([^}]+)\}", tex) and len(keys) == 22
assert tex.count("\\graph{") == 3 and tex.count("\\section{") == 7
print("Citation order and counts checked")
