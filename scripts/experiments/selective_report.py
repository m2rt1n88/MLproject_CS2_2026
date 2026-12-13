from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without a tabulate dependency."""
    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in r] for r in df.itertuples(index=False, name=None)]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {
        "n": int(len(y)),
        "acc": float(((p > .5) == y).mean()),
        "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_conf": float(np.mean(np.abs(p - .5))),
    }


def coverage_table(p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Keep only matches with |p-0.5| >= t, i.e. above the confidence threshold."""
    rows = []
    for t in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        keep = np.abs(p - .5) >= t
        if keep.sum() == 0:
            continue
        m = metrics(p[keep], y[keep])
        rows.append({"threshold": f"{t:.2f}", "kept": m["n"],
                     "coverage": f"{keep.mean():.1%}", "subset accuracy": f"{m['acc']:.2%}",
                     "subset logloss": f"{m['logloss']:.4f}", "_acc": m["acc"]})
    return pd.DataFrame(rows)


def calibration_table(p: np.ndarray, y: np.ndarray) -> tuple[pd.DataFrame, float]:
    edges = np.array([0., .35, .45, .50, .55, .60, .65, 1.])
    b = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    rows = []
    ece = 0.0
    for k in range(len(edges) - 1):
        sel = b == k
        if sel.sum() == 0:
            continue
        pred, act = float(p[sel].mean()), float(y[sel].mean())
        ece += sel.mean() * abs(pred - act)
        rows.append({"prediction bin": f"[{edges[k]:.2f},{edges[k+1]:.2f})", "matches": int(sel.sum()),
                     "mean prediction": f"{pred:.3f}", "observed win rate": f"{act:.3f}",
                     "bias": f"{pred - act:+.3f}"})
    return pd.DataFrame(rows), ece


def tier_table(p: np.ndarray, y: np.ndarray, tier: pd.Series) -> pd.DataFrame:
    d = pd.DataFrame({"tier": tier.to_numpy(), "p": p, "y": y})
    rows = []
    for name, g in d.groupby("tier", dropna=False):
        m = metrics(g.p.to_numpy(), g.y.to_numpy())
        rows.append({"tier": str(name), "matches": m["n"], "share": f"{len(g)/len(d):.1%}",
                     "accuracy": f"{m['acc']:.2%}", "logloss": f"{m['logloss']:.4f}"})
    return pd.DataFrame(rows)


def target_arithmetic(p: np.ndarray, y: np.ndarray, tier: pd.Series) -> str:
    """Accuracy each tier would need for a 70% full-field result."""
    d = pd.DataFrame({"tier": tier.to_numpy(), "p": p, "y": y}).dropna(subset=["tier"])
    if d.empty:
        return "(no tier column, skipped)"
    share = d.groupby("tier").size() / len(d)
    acc = d.groupby("tier").apply(lambda g: ((g.p > .5) == g.y).mean(), include_groups=False)
    now = float((share * acc).sum())
    lines = [f"current tier-weighted accuracy = {now:.2%} (per tier: "
             + ", ".join(f"{k} {share[k]:.1%}x{acc[k]:.2%}" for k in share.index) + ")",
             f"shortfall to 70% full field: {0.70 - now:+.1%}."]
    lowest = acc.idxmin()
    rest_share = float(1 - share[lowest])
    need_rest = (0.70 - float(share[lowest] * acc[lowest])) / rest_share
    if need_rest > 1.0:
        lines.append(f"If {lowest} stays at {acc[lowest]:.2%}, the remaining tiers would need more than 100% "
                     f"accuracy, so the target is arithmetically unreachable.")
    else:
        lines.append(f"If {lowest} stays at {acc[lowest]:.2%}, the remaining tiers average {need_rest:.2%}; "
                     f"if they only reach 65%, {lowest} needs "
                     f"{(0.70 - rest_share * 0.65) / float(share[lowest]):.2%}.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description='Coverage-accuracy curves, calibration and per-tier breakdown.')
    ap.add_argument("--pred", default=str(ROOT / "reports/release/logistic_regression_enhanced_val.csv"))
    ap.add_argument("--feat", default=str(ROOT / "data/processed/clean_v2/logistic_regression_enhanced/val.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pred = pd.read_csv(a.pred)
    y = pred["y_true"].to_numpy().astype(int)
    p = pred["p_team1"].to_numpy().astype(float)
    if not (0 <= p.min() and p.max() <= 1):
        raise ValueError("p_team1 is outside [0,1]")

    tier = pd.Series([np.nan] * len(pred))
    feat_path = Path(a.feat)
    if feat_path.exists():
        feat = pd.read_csv(feat_path, usecols=lambda c: c in
                           ("match_id", "tier", "date", "bo_missing", "tier1", "tier2", "tier3"))
        joined = pred[["match_id"]].merge(feat, on="match_id", how="left")
        if "tier" in joined:
            tier = joined["tier"]
        elif {"tier1", "tier2", "tier3"} <= set(joined.columns):
            # clean_v2 only carries one-hot columns, not a tier label
            tier = np.select(
                [joined["tier1"].eq(1), joined["tier2"].eq(1), joined["tier3"].eq(1)],
                ["tier1", "tier2", "tier3"], default="unknown")
            tier = pd.Series(tier, index=joined.index)

    out = []
    m = metrics(p, y)
    out.append(f"# Per-match report: {Path(a.pred).name}\n")
    out.append(f"{m['n']} matches - accuracy {m['acc']:.2%} - logloss {m['logloss']:.4f} "
               f"- Brier {m['brier']:.4f}\n")

    ct = coverage_table(p, y)
    out.append("\n## 1. Coverage against accuracy\n")
    out.append(md_table(ct.drop(columns="_acc")))

    cal, ece = calibration_table(p, y)
    out.append(f"\n## 2. Calibration (ECE = {ece:.4f}, lower is better)\n")
    out.append(md_table(cal))

    if tier.notna().any():
        tt = tier_table(p, y, tier)
        out.append("\n## 3. By tournament tier\n")
        out.append(md_table(tt))
        out.append("\n## 4. What each tier needs for 70% full field\n")
        out.append(target_arithmetic(p, y, tier))

    text = "\n".join(out)
    print(text)
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf8")
        print(f"\n[written] {out_path}", flush=True)


if __name__ == "__main__":
    main()
