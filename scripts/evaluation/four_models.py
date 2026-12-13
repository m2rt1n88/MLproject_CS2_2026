from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.core.match_splits_and_metrics import ROOT, chronological_folds
from scripts.training.train_release_models import design, partition, weights

OUT = ROOT / "reports/four_models"
FIG = ROOT / "reports/figures"
RELEASE = ROOT / "reports/release"
SEED = 2026
LR_C, LR_MULT = 0.001, 1.15
RF_TREES, RF_LEAF = 128, 36
NB_SMOOTH = 1e-9
KNN_KS = [5, 15, 45, 135, 405]

TRAIN = VAL = None


# ---------------------------------------------------------------- metrics
def metrics(p, y):
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "acc": float(((p > .5) == y).mean()),
        "logloss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
        "brier": float(np.mean((p - y) ** 2)),
    }


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean())
                     for k in range(bins) if (b == k).any()))


def acc_at_coverage(p, y, cov):
    k = max(1, int(round(cov * len(p))))
    idx = np.argsort(-np.abs(p - .5))[:k]
    return float(((p[idx] > .5) == y[idx]).mean())


# ---------------------------------------------------------------- four trainers
def fit_nb(X, y, w, smoothing=NB_SMOOTH):
    m = GaussianNB(var_smoothing=smoothing)
    m.fit(np.vstack([X, -X]), np.r_[y, 1 - y], sample_weight=np.tile(w, 2))
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_lr(X, y, w):
    both = np.vstack([X, -X])
    sc = StandardScaler(with_mean=False).fit(both)
    m = LogisticRegression(C=LR_C, fit_intercept=False, max_iter=1200)
    m.fit(sc.transform(both), np.r_[y, 1 - y], sample_weight=np.tile(w, 2))
    return lambda Z: expit(m.decision_function(sc.transform(Z)) * LR_MULT)


def fit_rf(X, y, w):
    m = RandomForestClassifier(n_estimators=RF_TREES, min_samples_leaf=RF_LEAF,
                               max_features="sqrt", n_jobs=1, random_state=SEED)
    m.fit(np.vstack([X, -X]), np.r_[y, 1 - y], sample_weight=np.tile(w, 2))
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_knn(X, y, w, k=135):
    """KNeighborsClassifier accepts no sample_weight, so w is unused here."""
    both = np.vstack([X, -X])
    sc = StandardScaler().fit(both)          # KNN is scale sensitive, so the design must be standardised
    m = KNeighborsClassifier(n_neighbors=k, weights="uniform", n_jobs=1)
    m.fit(sc.transform(both), np.r_[y, 1 - y])
    return lambda Z: m.predict_proba(sc.transform(Z))[:, 1]


def run(fitter, Xtr, ytr, Xva, yva, folds, **kw):
    oof = np.full(len(ytr), np.nan)
    for i, j in folds:
        f = fitter(Xtr[i], ytr[i], weights(TRAIN.iloc[i]), **kw)
        oof[j] = f(Xtr[j])
    mask = ~np.isnan(oof)
    f = fitter(Xtr, ytr, weights(TRAIN), **kw)
    pva = f(Xva)
    mo, mv = metrics(oof[mask], ytr[mask]), metrics(pva, yva)
    return {
        "oof_n": int(mask.sum()),
        "oof_acc": mo["acc"], "oof_logloss": mo["logloss"],
        "val_acc": mv["acc"], "val_logloss": mv["logloss"], "val_brier": mv["brier"],
        "val_ece": ece(pva, yva),
        "val_acc50": acc_at_coverage(pva, yva, .50),
        "_val": pva, "_oof": oof,
    }


def main():
    global TRAIN, VAL
    OUT.mkdir(parents=True, exist_ok=True)
    TRAIN, VAL = partition("train"), partition("val")
    folds = list(chronological_folds(TRAIN))
    Xtr_df, Xva_df = design(TRAIN), design(VAL)
    Xtr, Xva = Xtr_df.to_numpy(float), Xva_df.to_numpy(float)
    ytr, yva = TRAIN.team1_won.to_numpy(), VAL.team1_won.to_numpy()
    print(f"train {len(TRAIN):,}  val {len(VAL):,}  {Xtr.shape[1]} features  {len(folds)} folds", flush=True)

    # ---- KNN: sweep the neighbourhood size, select on OOF log loss ----
    knn_rows = []
    for k in KNN_KS:
        r = run(fit_knn, Xtr, ytr, Xva, yva, folds, k=k)
        knn_rows.append({"k": k, **{x: r[x] for x in
                                    ("oof_acc", "oof_logloss", "val_acc", "val_logloss", "val_ece")}})
        print(f"  KNN k={k:<4} val={r['val_acc']:.4f}/{r['val_logloss']:.4f} "
              f"ECE={r['val_ece']:.4f} | oof={r['oof_acc']:.4f}/{r['oof_logloss']:.4f}", flush=True)
    knn_df = pd.DataFrame(knn_rows)
    best_k = int(knn_df.loc[knn_df.oof_logloss.idxmin(), "k"])
    print(f"  -> KNN best k={best_k}", flush=True)

    # ---- main comparison ----
    MODELS = [
        ("naive Bayes", "GaussianNB (default var_smoothing=1e-9)", fit_nb, {}),
        ("logistic regression", f"C={LR_C}, no intercept, output multiplier {LR_MULT}", fit_lr, {}),
        ("random forest", f"{RF_TREES} trees, leaf floor {RF_LEAF} matches", fit_rf, {}),
        ("KNN", f"k={best_k}, standardised Euclidean distance, uniform weights", fit_knn, {"k": best_k}),
    ]

    rows, preds = [], {}
    for name, desc, fitter, kw in MODELS:
        r = run(fitter, Xtr, ytr, Xva, yva, folds, **kw)
        preds[name] = {"val": r.pop("_val"), "oof": r.pop("_oof")}
        rows.append({"model": name, "setting": desc, **r})
        print(f"  {name:<20} val acc={r['val_acc']:.4f} ll={r['val_logloss']:.4f} "
              f"ECE={r['val_ece']:.4f} | oof acc={r['oof_acc']:.4f} ll={r['oof_logloss']:.4f}",
              flush=True)

    ref = pd.read_csv(RELEASE / "logistic_regression_enhanced_val.csv").set_index("match_id").loc[VAL.match_id].p_team1.to_numpy()
    diff = float(np.max(np.abs(preds["logistic regression"]["val"] - ref)))
    print(f"\nlogistic regression vs released model, max probability difference: {diff:.3e}")
    if diff > 1e-6:
        raise SystemExit("The logistic regression branch does not reproduce the released model, so the comparison is not comparable")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    knn_df.to_csv(OUT / "knn_sweep.csv", index=False)

    nb = df[df.model.eq("naive Bayes")].iloc[0]
    lr = df[df.model.eq("logistic regression")].iloc[0]
    rf = df[df.model.eq("random forest")].iloc[0]
    kn = df[df.model.eq("KNN")].iloc[0]
    base = 0.6931471805599453

    # ---- report ----
    md = ["# Four classifiers", "",
          f"41 columns, chronological split, mirror augmentation; logistic regression reproduces the release model "
          f"to {diff:.1e}; constant 50% gives log loss {base:.4f}", "",
          "## 1. Results", "",
          "| model | val accuracy | val log loss | val Brier | val ECE | accuracy at 50% coverage |",
          "|---|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        md.append(f"| {r.model} | {r.val_acc:.2%} | {r.val_logloss:.4f} | {r.val_brier:.4f} | "
                  f"{r.val_ece:.4f} | {r.val_acc50:.2%} |")
    md += ["", "## 2. KNN neighbourhood sweep (selected on OOF log loss)", "",
           "| k | val accuracy | val log loss | val ECE | OOF log loss |",
           "|---:|---:|---:|---:|---:|"]
    for _, r in knn_df.iterrows():
        md.append(f"| {r.k} | {r.val_acc:.2%} | {r.val_logloss:.4f} | {r.val_ece:.4f} | "
                  f"{r.oof_logloss:.4f} |")
    md += ["", f"selected k = {best_k}", "",
           "## 3. Spread across the four models", "",
           "| metric | min | max | spread |", "|---|---:|---:|---:|",
           f"| accuracy | {df.val_acc.min():.2%} | {df.val_acc.max():.2%} | {(df.val_acc.max() - df.val_acc.min()) * 100:.2f}pp |",
           f"| log loss | {df.val_logloss.min():.4f} | {df.val_logloss.max():.4f} | {df.val_logloss.max() - df.val_logloss.min():.4f} |",
           f"| ECE | {df.val_ece.min():.4f} | {df.val_ece.max():.4f} | {df.val_ece.max() - df.val_ece.min():.4f} |",
           "", "## 4. Reproduction", "", "```powershell", "python -B -m scripts.evaluation.four_models", "```", ""]
    (OUT / "MODELS_COMPARISON.md").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "MODELS_COMPARISON.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"\n[written] {OUT/'metrics.csv'}\n[written] {OUT/'knn_sweep.csv'}\n"
          f"[written] {OUT/'MODELS_COMPARISON.md'}")

    # ---- figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11,
                             "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
                             "axes.spines.top": False, "axes.spines.right": False})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
        colors = {"naive Bayes": "#c05621", "logistic regression": "#2b6cb0",
                  "random forest": "#2f855a", "KNN": "#6b46c1"}
        offs = {"random forest": (8, 14, "left"), "logistic regression": (10, 16, "left"),
                "naive Bayes": (-10, 12, "right"), "KNN": (10, -14, "left")}
        for _, r in df.iterrows():
            a1.scatter(r.val_logloss, r.val_acc * 100, s=170, color=colors[r.model],
                       zorder=4, edgecolor="white", linewidth=1.2)
            dx, dy, ha = offs[r.model]
            a1.annotate(f"{r.model}\n{r.val_logloss:.3f} / {r.val_acc:.2%}",
                        xy=(r.val_logloss, r.val_acc * 100), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center",
                        fontsize=9.5, color=colors[r.model])
        a1.axvline(base, color="#8a8a8a", linestyle="--", linewidth=1.2)
        a1.text(base, 64.42, "  constant 50% (log loss 0.693)", fontsize=8.5,
                color="#8a8a8a", ha="left", va="top")
        a1.set_xlabel("val log loss (lower is better)")
        a1.set_ylabel("val accuracy, %")
        a1.set_title("Accuracy is nearly identical; probability quality is not", pad=10)
        a1.set_xlim(0.55, 1.70)
        a1.set_ylim(62.2, 64.6)
        a1.grid(color="#eeeeee")
        a1.set_axisbelow(True)

        a2.plot([0, 1], [0, 1], color="#8a8a8a", linestyle="--", linewidth=1.2, label="perfect calibration")
        for name in ("naive Bayes", "logistic regression", "random forest", "KNN"):
            p = preds[name]["val"]
            idx = np.clip(np.digitize(p, np.linspace(0, 1, 11)) - 1, 0, 9)
            xs, ys = [], []
            for k in range(10):
                m = idx == k
                if m.sum() >= 15:
                    xs.append(p[m].mean()); ys.append(yva[m].mean())
            a2.plot(xs, ys, "o-", color=colors[name], linewidth=1.8, markersize=5, label=name)
        a2.set_xlabel("predicted probability")
        a2.set_ylabel("observed win rate")
        a2.set_title("Reliability: distance from the diagonal", pad=10)
        a2.legend(frameon=False, fontsize=9, loc="upper left")
        a2.grid(color="#eeeeee")
        a2.set_axisbelow(True)
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "four_models.png")
        plt.close(fig)
        print(f"[written] {FIG/'four_models.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"[skip figure] {e}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
