from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from scripts.core.match_splits_and_metrics import ROOT

RELEASE = ROOT / "reports/release"
CLEAN = ROOT / "data/processed/clean_v2"
OUT = ROOT / "reports/calibration"
MD = ROOT / "reports/CALIBRATION.md"
RNG = np.random.default_rng(2026)
N_BOOT = 2000


def clip(p):
    return np.clip(p, 1e-15, 1 - 1e-15)


def acc(p, y):
    return float(((p > .5) == y).mean())


def logloss(p, y):
    q = clip(p)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def mce(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    worst = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            worst = max(worst, abs(p[m].mean() - y[m].mean()))
    return float(worst)


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for k in range(bins):
        m = b == k
        if not m.any():
            continue
        rows.append({"bin": f"[{edges[k]:.1f},{edges[k+1]:.1f})", "matches": int(m.sum()),
                     "share": f"{m.mean():.1%}", "mean prediction": f"{p[m].mean():.3f}",
                     "observed frequency": f"{y[m].mean():.3f}", "bias": f"{p[m].mean()-y[m].mean():+.3f}"})
    return pd.DataFrame(rows)


def boot_ci(values, stat="mean", n=N_BOOT, lo=2.5, hi=97.5):
    idx = RNG.integers(0, len(values), size=(n, len(values)))
    s = values[idx].mean(axis=1) if stat == "mean" else (values[idx] > .5).mean(axis=1)
    return float(np.percentile(s, lo)), float(np.percentile(s, hi))


def load():
    feat_paths = {"oof": CLEAN / "logistic_regression_enhanced/train.csv", "val": CLEAN / "logistic_regression_enhanced/val.csv",
                  "test": RELEASE / "test_features.csv"}
    out = {}
    for split in ("oof", "val", "test"):
        pred = pd.read_csv(RELEASE / f"logistic_regression_enhanced_{split}.csv")
        feat = pd.read_csv(feat_paths[split],
                           usecols=lambda c: c in ("match_id", "tier1", "tier2", "tier3", "date"))
        df = pred.merge(feat, on="match_id", how="left")
        df["tier"] = np.select(
            [df.tier1.eq(1), df.tier2.eq(1), df.tier3.eq(1)],
            ["Tier 1", "Tier 2", "Tier 3"], default="unknown")
        out[split] = df
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    oof, val, test = d["oof"], d["val"], d["test"]
    md = ["# Probability calibration: reliability, tiers and selective prediction", ""]
    js = {}

    # ---------- 1 the three scopes ----------
    md += ["## 1. Overview of the three scopes", "",
           "| scope | matches | accuracy | log loss | Brier | ECE | MCE |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name, df in (("training out-of-fold", oof), ("development validation", val), ("**final test**", test)):
        p, y = df.p_team1.to_numpy(), df.y_true.to_numpy()
        md.append(f"| {name} | {len(df):,} | {acc(p,y):.2%} | {logloss(p,y):.4f} | "
                  f"{brier(p,y):.4f} | {ece(p,y):.4f} | {mce(p,y):.4f} |")
        js[name] = {"n": len(df), "acc": acc(p, y), "logloss": logloss(p, y),
                    "brier": brier(p, y), "ece": ece(p, y), "mce": mce(p, y)}

    # ---------- 2 reliability bins ----------
    md += ["", "## 2. Reliability on the final test split", ""]
    rt = reliability(test.p_team1.to_numpy(), test.y_true.to_numpy())
    md += ["| prediction bin | matches | share | mean prediction | observed frequency | bias |",
           "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r['bin']} | {r['matches']} | {r['share']} | {r['mean prediction']} | "
           f"{r['observed frequency']} | {r['bias']} |" for _, r in rt.iterrows()]
    md += ["", "![reliability](figures/reliability.png)", ""]

    # ---------- 3 is a calibrator needed ----------
    md += ["", "## 3. Whether an extra calibrator helps (fitted on OOF, scored on val)", ""]
    po, yo = oof.p_team1.to_numpy(), oof.y_true.to_numpy()
    pv, yv = val.p_team1.to_numpy(), val.y_true.to_numpy()
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(clip(po)).reshape(-1, 1), yo)
    pv_platt = platt.predict_proba(logit(clip(pv)).reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(po, yo)
    pv_iso = iso.predict(pv)
    md += ["| option | val accuracy | val log loss | delta log loss | 95% CI (paired) | val ECE |",
           "|---|---:|---:|---:|---|---:|"]
    base_ll = logloss(pv, yv)
    idx = RNG.integers(0, len(yv), size=(N_BOOT, len(yv)))
    for name, p in (("no extra calibration (release model)", pv), ("Platt scaling", pv_platt),
                    ("isotonic regression", pv_iso)):
        dd = -(yv * np.log(clip(p)) + (1 - yv) * np.log(1 - clip(p))) \
             + (yv * np.log(clip(pv)) + (1 - yv) * np.log(1 - clip(pv)))
        lo_, hi_ = np.percentile(dd[idx].mean(axis=1), [2.5, 97.5])
        md.append(f"| {name} | {acc(p,yv):.2%} | {logloss(p,yv):.4f} | "
                  f"{logloss(p,yv)-base_ll:+.5f} | [{lo_:+.5f}, {hi_:+.5f}] | {ece(p,yv):.4f} |")
    md.append("")

    # ---------- 4 tiers ----------
    md += ["", "## 4. By tournament tier (test split)", "",
           "| tier | matches | share | accuracy | log loss | ECE |", "|---|---:|---:|---:|---:|---:|"]
    for tier, g in test.groupby("tier"):
        p, y = g.p_team1.to_numpy(), g.y_true.to_numpy()
        md.append(f"| {tier} | {len(g)} | {len(g)/len(test):.1%} | {acc(p,y):.2%} | "
                  f"{logloss(p,y):.4f} | {ece(p,y):.4f} |")
    md.append("")

    # ---------- 5 selective prediction ----------
    md += ["", "## 5. Selective prediction (|p - 0.5| threshold)", "",
           "| threshold | kept | coverage | subset accuracy | 95% CI | subset log loss |",
           "|---|---:|---:|---:|---|---:|"]
    p, y = test.p_team1.to_numpy(), test.y_true.to_numpy()
    conf = np.abs(p - .5)
    rows_sel = []
    for thr in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        m = conf >= thr
        if m.sum() < 30:
            continue
        a = acc(p[m], y[m])
        lo, hi = boot_ci(((p[m] > .5) == y[m]).astype(float))
        md.append(f"| {thr:.2f} | {m.sum()} | {m.mean():.1%} | **{a:.2%}** | "
                  f"[{lo:.2%}, {hi:.2%}] | {logloss(p[m], y[m]):.4f} |")
        rows_sel.append({"thr": thr, "n": int(m.sum()), "cov": float(m.mean()),
                         "acc": a, "lo": lo, "hi": hi, "ll": logloss(p[m], y[m])})
    js["selective"] = rows_sel
    md += ["", "![coverage-accuracy curve](figures/selective.png)", ""]

    # ---------- 6 intervals ----------
    md += ["", "## 6. 95% intervals of the test metrics", "",
           "| metric | point estimate | 95% CI |", "|---|---:|---|"]
    lo_a, hi_a = boot_ci(((p > .5) == y).astype(float))
    md.append(f"| accuracy | {acc(p,y):.2%} | [{lo_a:.2%}, {hi_a:.2%}] |")
    q = clip(p)
    per_sample = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    ll_lo, ll_hi = boot_ci(per_sample)
    md.append(f"| log loss | {logloss(p,y):.4f} | [{ll_lo:.4f}, {ll_hi:.4f}] |")
    js["ci"] = {"acc": [lo_a, hi_a], "logloss": [ll_lo, ll_hi]}
    md.append("")

    # ---------- 7 against other models ----------
    md += ["", "## 7. Against the 31-feature random forest and a 70% full-field target", "",
           "| model | test accuracy | test log loss | test ECE | accuracy at 50% coverage |",
           "|---|---:|---:|---:|---:|"]
    for stage, name in (("random_forest_31", "random forest (31 features)"), ("logistic_regression_enhanced", "enhanced logistic regression")):
        z = pd.read_csv(RELEASE / f"{stage}_test.csv")
        pp, yy = z.p_team1.to_numpy(), z.y_true.to_numpy()
        order = np.argsort(-np.abs(pp - .5))[: int(round(.5 * len(pp)))]
        md.append(f"| {name} | {acc(pp,yy):.2%} | {logloss(pp,yy):.4f} | {ece(pp,yy):.4f} | "
                  f"{acc(pp[order], yy[order]):.2%} |")

    # What each tier would have to reach for a 70% full-field accuracy, using the observed test tier mix.
    sh = test.tier.value_counts(normalize=True)
    ac = test.groupby("tier").apply(lambda g: acc(g.p_team1.to_numpy(), g.y_true.to_numpy()),
                                    include_groups=False)
    s3, a3 = float(sh.get("Tier 3", 0)), float(ac.get("Tier 3", 0))
    s12 = 1 - s3
    need_both = (0.70 - s3 * a3) / s12
    need_t1 = (0.70 - s3 * a3 - float(sh.get("Tier 2", 0)) * float(ac.get("Tier 2", 0))) / float(sh.get("Tier 1", 1))
    md += ["", "| target | Tier 1 needed | Tier 1 and 2 needed |", "|---|---:|---:|",
           f"| 70% full-field accuracy | {need_t1:.1%} | {need_both:.1%} |", ""]

    # ---------- 8 reproduction ----------
    md += ["", "## 8. Reproduction", "", "```powershell",
           "python -B -m scripts.features.build_test_features",
           "python -B -m scripts.evaluation.calibration_report",
           "```", ""]

    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text("\n".join(md) + "\n", encoding="utf8")
    (OUT / "metrics.json").write_text(json.dumps(js, indent=2) + "\n", encoding="utf8")
    print(f"[written] {MD}")
    print(f"[written] {OUT/'metrics.json'}")
    for name in ("training out-of-fold", "development validation", "**final test**"):
        r = js[name]
        print(f"  {name:<22} n={r['n']:>5} acc={r['acc']:.4f} ll={r['logloss']:.4f} ece={r['ece']:.4f}")


if __name__ == "__main__":
    main()
