"""Compute full lag 1..168 autocorrelation curve and binned next-hour high-state risk."""
from pathlib import Path
import csv
import math

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "数据"
OUT = ROOT / "结果"
FIG = ROOT / "图表"


def load_panel():
    # Load station capacities grouped by TAZID
    cap_by_zone = {}
    with open(DATA / "inf.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            taz = int(row["TAZID"])
            cap_by_zone[taz] = cap_by_zone.get(taz, 0.0) + float(row["charge_count"])

    # Load occupancy matrix
    times = []
    rows = []
    with open(DATA / "occupancy.csv", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col_zones = [int(c) for c in header[1:]]
        order = sorted(range(len(col_zones)), key=lambda i: col_zones[i])
        zones = [col_zones[i] for i in order]
        caps = [cap_by_zone[z] for z in zones]
        for r in reader:
            times.append(r[0])
            rows.append([float(r[1 + i]) / caps[k] for k, i in enumerate(order)])

    assert len(times) == 4344 and len(zones) == 275
    idx_val = times.index("2022-12-01 00:00:00")
    idx_test = times.index("2023-01-01 00:00:00")
    bounds = {
        "train": (168, idx_val),
        "val": (idx_val, idx_test),
        "test": (idx_test, len(times)),
    }
    return rows, bounds


def pearson_pooled(mat, a, b, lag):
    n = (b - a) * len(mat[0])
    sx = sy = sxx = syy = sxy = 0.0
    for j in range(a, b):
        cur = mat[j]
        prv = mat[j - lag]
        for x, y in zip(cur, prv):
            sx += x
            sy += y
            sxx += x * x
            syy += y * y
            sxy += x * y
    num = n * sxy - sx * sy
    den = math.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
    return num / den


def binned_next_high(mat, a, b):
    bins = [
        ("[0,0.4)", 0.0, 0.4, False),
        ("[0.4,0.6)", 0.4, 0.6, False),
        ("[0.6,0.7)", 0.6, 0.7, False),
        ("[0.7,0.8)", 0.7, 0.8, False),
        ("[0.8,0.9)", 0.8, 0.9, False),
        ("[0.9,1.0]", 0.9, 1.0, True),
    ]
    counts = [0] * len(bins)
    highs = [0] * len(bins)
    for j in range(a, b):
        cur = mat[j]
        prv = mat[j - 1]
        for y, x in zip(cur, prv):
            is_high = 1 if y >= 0.8 else 0
            for idx, (_, lo, hi, inc_hi) in enumerate(bins):
                if (x >= lo and x <= hi) if inc_hi else (x >= lo and x < hi):
                    counts[idx] += 1
                    highs[idx] += is_high
                    break
    return [
        (bins[i][0], counts[i], highs[i], 100.0 * highs[i] / counts[i] if counts[i] else 0.0)
        for i in range(len(bins))
    ]


def main():
    mat, bounds = load_panel()

    # Verify against existing autocorrelation.csv
    existing = {}
    with open(OUT / "autocorrelation.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            existing[(r["split"], int(r["lag"]))] = float(r["correlation"])

    acf_rows = []
    acf_coords = {"train": [], "test": []}
    for split in ("train", "test"):
        a, b = bounds[split]
        for lag in range(1, 169):
            c = pearson_pooled(mat, a, b, lag)
            if (split, lag) in existing:
                diff = abs(c - existing[(split, lag)])
                assert diff < 1e-6, f"Mismatch on {split} lag {lag}: {c} vs {existing[(split, lag)]}"
            acf_rows.append({"split": split, "lag": lag, "correlation": c})
            acf_coords[split].append((lag, c))

    with open(OUT / "autocorrelation_full.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "lag", "correlation"])
        w.writeheader()
        w.writerows(acf_rows)

    bin_rows = []
    bin_coords = {}
    for split in ("train", "test"):
        a, b = bounds[split]
        res = binned_next_high(mat, a, b)
        bin_coords[split] = res
        for label, n, h, pct in res:
            bin_rows.append({"split": split, "bin": label, "n": n, "next_high": h, "prob_pct": pct})

    with open(OUT / "transition_by_level.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "bin", "n", "next_high", "prob_pct"])
        w.writeheader()
        w.writerows(bin_rows)

    # Print summary
    print("=== Verified ACF key lags ===")
    for split in ("train", "test"):
        d = dict(acf_coords[split])
        print(split, {k: round(d[k], 4) for k in (1, 6, 12, 24, 48, 72, 168)})
    print("\n=== Binned P(S_{t+1}=1 | r_t) (%) ===")
    for split in ("train", "test"):
        print(split, [(b, n, h, round(p, 2)) for b, n, h, p in bin_coords[split]])

    # Write clean pgfplots data files (tab-separated) for native TeX plotting
    with open(FIG / "acf_curve.dat", "w", encoding="utf-8") as f:
        f.write("lag train test\n")
        for (l1, c_tr), (l2, c_te) in zip(acf_coords["train"], acf_coords["test"]):
            assert l1 == l2
            f.write(f"{l1} {c_tr:.6f} {c_te:.6f}\n")

    with open(FIG / "level_prob.dat", "w", encoding="utf-8") as f:
        f.write("idx train test\n")
        for idx, (tr, te) in enumerate(zip(bin_coords["train"], bin_coords["test"]), 1):
            f.write(f"{idx} {tr[3]:.4f} {te[3]:.4f}\n")

    print("\nWrote 图表/acf_curve.dat and 图表/level_prob.dat")


if __name__ == "__main__":
    main()
