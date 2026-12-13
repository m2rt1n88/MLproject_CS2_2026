from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.core.match_splits_and_metrics import ROOT, chronological_folds
from scripts.training.train_release_models import design, partition, weights

REPORT = ROOT / "reports/release"
C_DEFAULT = 0.001
MULT_DEFAULT = 1.15

# ---- the 41 columns split into eight semantic groups covering every column ----
GROUPS: dict[str, list[str]] = {
    "elo": ["diff_elo", "diff_map_elo"],
    "form": ["diff_win_rate10", "diff_opponent_weighted_form10", "diff_streak",
             "diff_rest_days", "diff_matches7d", "diff_prior_matches"],
    "roster": ["diff_last_overlap", "diff_lineup_run", "diff_lineup_age",
               "diff_prior_adr", "diff_prior_kast", "diff_players_with_stats"],
    "map_pool": ["diff_maps180", "diff_pool_size", "diff_map_best",
                 "diff_map_mean", "diff_shared_map_rate"],
    "h2h": ["diff_h2h_rate"],
    "strength": ["diff_graph90", "diff_graph270", "diff_team_player", "diff_player_team",
                 "diff_roster_strength", "diff_typical_tier", "diff_elite_share",
                 "diff_sweep_margin", "diff_round_margin", "diff_opponent_strength",
                 "diff_opponent_tier"],
    "experience": ["log_experience"],
    "interactions": ["diff_graph90_bo1", "diff_graph90_bo5", "diff_graph90_tier1",
                     "diff_team_player_bo1", "diff_team_player_bo5", "diff_team_player_tier1",
                     "diff_elo_bo1", "diff_elo_bo5", "diff_elo_tier1"],
}


NAMES = {"elo": "Elo difference", "form": "recent form", "roster": "roster", "map_pool": "map pool",
         "h2h": "head to head", "strength": "graph strength", "experience": "experience",
         "interactions": "format and tier interactions"}


def cols_label(n: int) -> str:
    return f"{n} column" if n == 1 else f"{n} columns"


def fit_lr(X: np.ndarray, y: np.ndarray, w: np.ndarray, C: float = C_DEFAULT):
    """Identical to the release-model training path: mirror, scale without centring, then logistic regression."""
    both = np.vstack([X, -X])
    scaler = StandardScaler(with_mean=False).fit(both)
    est = LogisticRegression(C=C, fit_intercept=False, max_iter=1200)
    est.fit(scaler.transform(both), np.r_[y, 1 - y], sample_weight=np.tile(w, 2))
    return est, scaler


def predict_lr(est, scaler, X: np.ndarray, mult: float = MULT_DEFAULT) -> np.ndarray:
    return expit(est.decision_function(scaler.transform(X)) * mult)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "n": int(len(y)),
        "acc": float(((p > .5) == y).mean()),
        "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier": float(np.mean((p - y) ** 2)),
    }


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean())
                     for k in range(bins) if (b == k).any()))


def run_config(Xtr: np.ndarray, Xva: np.ndarray, train: pd.DataFrame,
               folds, mult: float = MULT_DEFAULT) -> dict:
    ytr = train.team1_won.to_numpy()
    yva = YVAL

    oof = np.full(len(train), np.nan)
    for i, j in folds:
        est, sc = fit_lr(Xtr[i], ytr[i], weights(train.iloc[i]))
        oof[j] = predict_lr(est, sc, Xtr[j], mult)
    mask = ~np.isnan(oof)

    est, sc = fit_lr(Xtr, ytr, weights(train))
    pva = predict_lr(est, sc, Xva, mult)

    mo = metrics(oof[mask], ytr[mask])
    mv = metrics(pva, yva)
    return {
        "oof_n": int(mask.sum()),
        "oof_acc": mo["acc"], "oof_logloss": mo["logloss"], "oof_brier": mo["brier"],
        "oof_ece": ece(oof[mask], ytr[mask]),
        "val_acc": mv["acc"], "val_logloss": mv["logloss"], "val_brier": mv["brier"],
        "val_ece": ece(pva, yva),
        "_oof": oof, "_val": pva,
    }


YVAL = np.array([])  # set in main


def main() -> None:
    global YVAL
    ap = argparse.ArgumentParser(description='Feature ablation: drop feature groups, retrain, and measure the loss.')
    ap.add_argument("--out", default=str(ROOT / "reports/ablation"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, val = partition("train"), partition("val")
    YVAL = val.team1_won.to_numpy()
    folds = list(chronological_folds(train))
    print(f"train {len(train):,}  val {len(val):,}  folds {len(folds)}", flush=True)

    Xtr_full = design(train)
    Xva_full = design(val)
    cols_all = list(Xtr_full.columns)
    if len(cols_all) != 41:
        raise SystemExit(f"design() should emit 41 columns, got {len(cols_all)}")
    print(f"design matrix train {Xtr_full.shape} / val {Xva_full.shape}", flush=True)

    covered = sorted(c for g in GROUPS.values() for c in g)
    if covered != sorted(cols_all):
        raise SystemExit(f"Grouping mismatch; ungrouped {set(cols_all)-set(covered)}, extra {set(covered)-set(cols_all)}")

    configs: list[tuple[str, str, list[str]]] = [("full", "all 41 columns (the release model)", cols_all)]
    for g, gc in GROUPS.items():
        keep = [c for c in cols_all if c not in gc]
        if keep:
            configs.append((f"drop_{g}", f"drop '{NAMES[g]}' ({cols_label(len(gc))})", keep))
    for g, gc in GROUPS.items():
        configs.append((f"only_{g}", f"keep only '{NAMES[g]}' ({cols_label(len(gc))})",
                        [c for c in cols_all if c in gc]))

    rows, preds = [], {}
    for name, label, keep in configs:
        r = run_config(Xtr_full[keep].to_numpy(float), Xva_full[keep].to_numpy(float), train, folds)
        preds[name] = {"oof": r.pop("_oof"), "val": r.pop("_val")}
        rows.append({"config": name, "label": label, "n_cols": len(keep), **r})
        print(f"  {name:<18}{len(keep):>3} columns  val acc={r['val_acc']:.4f} ll={r['val_logloss']:.4f}"
              f" | oof acc={r['oof_acc']:.4f} ll={r['oof_logloss']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    for c in ("val_logloss", "oof_logloss", "val_acc", "oof_acc"):
        df["d_" + c] = df[c] - df.loc[df.config.eq("full"), c].iloc[0]
    base = df.loc[df.config.eq("full")].iloc[0]

    ref = pd.read_csv(REPORT / "logistic_regression_enhanced_val.csv").set_index("match_id").loc[val.match_id].p_team1.to_numpy()
    diff = float(np.max(np.abs(preds["full"]["val"] - ref)))
    print(f"\nmax probability difference between the full configuration and the released logistic_regression_enhanced_val.csv: {diff:.3e}", flush=True)
    if diff > 1e-6:
        raise SystemExit("The full configuration does not reproduce the released model, so the ablation is not comparable")

    df.to_csv(out / "metrics.csv", index=False)

    # ---- paired bootstrap: 95% interval of the log loss difference ----
    rng = np.random.default_rng(2026)
    yva = val.team1_won.to_numpy()

    def ll_vec(p):
        q = np.clip(p, 1e-15, 1 - 1e-15)
        return -(yva * np.log(q) + (1 - yva) * np.log(1 - q))

    lb = ll_vec(preds["full"]["val"])
    b_idx = rng.integers(0, len(lb), size=(2000, len(lb)))
    cis = {}
    for name in preds:
        d = ll_vec(preds[name]["val"]) - lb
        bs = d[b_idx].mean(axis=1)
        cis[name] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    df["d_val_lo"] = [cis[c][0] for c in df.config]
    df["d_val_hi"] = [cis[c][1] for c in df.config]
    df["val_sig"] = [(lo > 0) or (hi < 0) for lo, hi in zip(df.d_val_lo, df.d_val_hi)]
    print("\n95% CI of the val log loss difference (paired bootstrap, 2,000 draws):")
    for _, r in df[df.config.str.startswith("drop_")].sort_values("d_val_logloss", ascending=False).iterrows():
        star = "  <- significant" if r.val_sig else ""
        print(f"  {r.config:<18} {r.d_val_logloss:+.4f}  [{r.d_val_lo:+.4f}, {r.d_val_hi:+.4f}]{star}")
    df.to_csv(out / "metrics.csv", index=False)
    base = df.loc[df.config.eq("full")].iloc[0]

    chunks = []
    for name, d in preds.items():
        m = ~np.isnan(d["oof"])
        chunks.append(pd.DataFrame({"config": name, "split": "oof",
                                    "match_id": train.match_id.to_numpy()[m],
                                    "y_true": train.team1_won.to_numpy()[m],
                                    "p_team1": d["oof"][m]}))
        chunks.append(pd.DataFrame({"config": name, "split": "val", "match_id": val.match_id.to_numpy(),
                                    "y_true": val.team1_won.to_numpy(), "p_team1": d["val"]}))
    pd.concat(chunks, ignore_index=True).to_csv(out / "predictions.csv", index=False)

    # ---- summary table, reported first ----
    dr = df[df.config.str.startswith("drop_")].set_index("config")
    only_s = df[df.config.eq("only_strength")].iloc[0]
    concl = ["## 0. Summary", "",
             "| row | val accuracy | val log loss |", "|---|---:|---:|",
             f"| all 41 columns | {base.val_acc:.2%} | {base.val_logloss:.4f} |",
             f"| graph strength only (11 columns) | {only_s.val_acc:.2%} | {only_s.val_logloss:.4f} |"]
    for i in dr.sort_values("d_val_logloss", ascending=False).index:
        r = dr.loc[i]
        concl.append(f"| drop '{NAMES[i[5:]]}' | {r.val_acc:.2%} | {r.val_logloss:.4f} |")
    concl.append("")

    def pct(x):
        return f"{x:.2%}"

    md = ["# Feature ablation", "",
          f"train {len(train):,} / val {len(val):,}; OOF {sum(len(j) for _, j in folds):,} rows; "
          f"C={C_DEFAULT}, multiplier={MULT_DEFAULT}; full set reproduces the release model to {diff:.1e}", "",
          *concl,
          "## 1. Dropping one group at a time (larger delta = more important)", "",
          "| configuration | columns | val accuracy | val log loss | delta log loss | 95% CI | significant | OOF delta |",
          "|---|---:|---:|---:|---:|---|---:|---:|"]
    order = [base] + [r for _, r in df[df.config.str.startswith("drop_")]
                      .sort_values("d_val_logloss", ascending=False).iterrows()]
    for r in order:
        md.append(f"| {r.label} | {int(r.n_cols)} | {pct(r.val_acc)} | {r.val_logloss:.4f} | "
                  f"{r.d_val_logloss:+.4f} | [{r.d_val_lo:+.4f}, {r.d_val_hi:+.4f}] | "
                  f"{'yes' if r.val_sig else 'no'} | {r.d_oof_logloss:+.4f} |")

    md += ["", "![ablation](../figures/ablation.png)", "",
           "## 2. Keeping one group only (minimal control)", "",
           "| configuration | columns | val accuracy | val log loss | delta log loss | OOF log loss | delta log loss |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in df[df.config.str.startswith("only_")].sort_values("d_val_logloss").iterrows():
        md.append(f"| {r.label} | {int(r.n_cols)} | {pct(r.val_acc)} | {r.val_logloss:.4f} | "
                  f"{r.d_val_logloss:+.4f} | {r.oof_logloss:.4f} | {r.d_oof_logloss:+.4f} |")

    md.append("")
    report = out / 'ABLATION.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('\n'.join(md) + '\n', encoding='utf8')
    print(f"\n[written] {out/'metrics.csv'}\n[written] {report}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
