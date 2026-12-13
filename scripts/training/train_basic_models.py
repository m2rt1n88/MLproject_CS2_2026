from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from scripts.core.match_splits_and_metrics import ROOT, chronological_folds
from scripts.training.train_release_models import design, partition, weights

OUT = ROOT / "reports/basic_models"
FIG = ROOT / "reports/figures"
SEED = 2026
TREE_DEPTHS = [2, 3, 5, 8, 12, None]
TREE_LEAF = 36                                    # same leaf floor as random forest (31 features)
NB_SMOOTHING = [1e-9, 1e-6, 1e-3, 1e-1, 1.0]      # 1e-9 is the sklearn default
RF_LEAF, RF_TREES = 36, 128

TRAIN = VAL = None  # set in main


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


# ---------------------------------------------------------------- trainers
def fit_tree(X, y, w, depth=TREE_LEAF, leaf=TREE_LEAF):
    both, yb = np.vstack([X, -X]), np.r_[y, 1 - y]
    m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=SEED)
    m.fit(both, yb, sample_weight=np.tile(w, 2))
    return m


def fit_gnb(X, y, w, smoothing=1e-9):
    both, yb = np.vstack([X, -X]), np.r_[y, 1 - y]
    m = GaussianNB(var_smoothing=smoothing)
    m.fit(both, yb, sample_weight=np.tile(w, 2))
    return m


def fit_rf(X, y, w, leaf=RF_LEAF, trees=RF_TREES):
    both, yb = np.vstack([X, -X]), np.r_[y, 1 - y]
    m = RandomForestClassifier(n_estimators=trees, min_samples_leaf=leaf,
                               max_features="sqrt", n_jobs=1, random_state=SEED)
    m.fit(both, yb, sample_weight=np.tile(w, 2))
    return m


FITTERS = {"decision tree": fit_tree, "naive Bayes": fit_gnb, "random forest": fit_rf}


# ---------------------------------------------------------------- one configuration
def run_config(kind, Xtr, ytr, Xva, yva, folds, **kw):
    fit = FITTERS[kind]
    oof = np.full(len(ytr), np.nan)
    for i, j in folds:
        m = fit(Xtr[i], ytr[i], weights(TRAIN.iloc[i]), **kw)
        oof[j] = m.predict_proba(Xtr[j])[:, 1]
    mask = ~np.isnan(oof)
    m = fit(Xtr, ytr, weights(TRAIN), **kw)
    pva = m.predict_proba(Xva)[:, 1]
    mtr = metrics(m.predict_proba(Xtr)[:, 1], ytr)
    mo = metrics(oof[mask], ytr[mask])
    mv = metrics(pva, yva)
    return {"train_acc": mtr["acc"],
            "oof_n": int(mask.sum()),
            "oof_acc": mo["acc"], "oof_logloss": mo["logloss"],
            "val_acc": mv["acc"], "val_logloss": mv["logloss"], "val_ece": ece(pva, yva)}


def main():
    global TRAIN, VAL
    OUT.mkdir(parents=True, exist_ok=True)
    TRAIN, VAL = partition("train"), partition("val")
    folds = list(chronological_folds(TRAIN))
    Xtr_df, Xva_df = design(TRAIN), design(VAL)
    cols = list(Xtr_df.columns)
    Xtr, Xva = Xtr_df.to_numpy(float), Xva_df.to_numpy(float)
    ytr, yva = TRAIN.team1_won.to_numpy(), VAL.team1_won.to_numpy()
    print(f"train {len(TRAIN):,}  val {len(VAL):,}  {len(cols)} features  {len(folds)} folds", flush=True)

    rows = []

    # ---- 1. decision tree: depth sweep (overfitting before bagging) ----
    for d in TREE_DEPTHS:
        r = run_config("decision tree", Xtr, ytr, Xva, yva, folds, depth=d, leaf=TREE_LEAF)
        rows.append({"model": "decision tree", "setting": f"max_depth={d}", **r})
        print(f"  decision tree depth={str(d):<5} train={r['train_acc']:.4f} "
              f"val={r['val_acc']:.4f}/{r['val_logloss']:.4f} ECE={r['val_ece']:.4f}", flush=True)

    # ---- 2. naive Bayes: variance smoothing sweep ----
    for s in NB_SMOOTHING:
        r = run_config("naive Bayes", Xtr, ytr, Xva, yva, folds, smoothing=s)
        rows.append({"model": "naive Bayes", "setting": f"var_smoothing={s:g}", **r})
        print(f"  naive Bayes s={s:<7g} val={r['val_acc']:.4f}/{r['val_logloss']:.4f} "
              f"ECE={r['val_ece']:.4f}", flush=True)

    # ---- 3. random forest on the same 41 columns: the bagging control ----
    r = run_config("random forest", Xtr, ytr, Xva, yva, folds)
    rows.append({"model": "random forest", "setting": f"41 columns / 128 trees / leaf={RF_LEAF}", **r})
    print(f"  random forest (41 columns) val={r['val_acc']:.4f}/{r['val_logloss']:.4f} "
          f"ECE={r['val_ece']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)

    best = {}
    for name in ("decision tree", "naive Bayes"):
        sub = df[df.model.eq(name)]
        b = sub.loc[sub.oof_logloss.idxmin()]
        best[name] = b
        print(f"\n{name} best by OOF log loss: {b.setting}  "
              f"val={b.val_acc:.4f}/{b.val_logloss:.4f}  ECE={b.val_ece:.4f}", flush=True)

    # Unbounded-depth single tree with the same leaf floor as the forest
    tree_same_leaf = df[(df.model.eq("decision tree")) & (df.setting.eq("max_depth=None"))].iloc[0]
    rf41 = df[df.model.eq("random forest")].iloc[0]

    # ---- 4. decision tree feature importance (cross-check with the ablation) ----
    dstr = best["decision tree"].setting.split("=")[1]
    m = fit_tree(Xtr, ytr, weights(TRAIN), depth=None if dstr == "None" else int(dstr),
                 leaf=TREE_LEAF)
    imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)

    # ---- 5. report ----
    md = ["# Baseline models: decision tree and naive Bayes", "",
          f"train {len(TRAIN):,} / val {len(VAL):,}; 41 columns, mirror augmentation, 365-day weights", "",
          "## 1. Decision tree: depth sweep", "",
          "| setting | train accuracy | val accuracy | val log loss | val ECE | OOF accuracy | OOF log loss |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in df[df.model.eq("decision tree")].iterrows():
        md.append(f"| {r.setting} | {r.train_acc:.2%} | {r.val_acc:.2%} | {r.val_logloss:.4f} | "
                  f"{r.val_ece:.4f} | {r.oof_acc:.2%} | {r.oof_logloss:.4f} |")

    md += ["", "## 2. Naive Bayes: variance smoothing sweep", "",
           "| setting | val accuracy | val log loss | val ECE | OOF accuracy | OOF log loss |",
           "|---|---:|---:|---:|---:|---:|"]
    for _, r in df[df.model.eq("naive Bayes")].iterrows():
        md.append(f"| {r.setting} | {r.val_acc:.2%} | {r.val_logloss:.4f} | {r.val_ece:.4f} | "
                  f"{r.oof_acc:.2%} | {r.oof_logloss:.4f} |")

    md += ["", "## 3. Comparison with existing models (same 1,968-match validation set)", "",
           "| model | val accuracy | val log loss | note |", "|---|---:|---:|---|",
           "| always team1 | 56.96% | — | lower bound |",
           "| random forest (31 features) | 61.59% | 0.6442 | existing baseline |",
           "| enhanced logistic regression | 63.26% | 0.6338 | release model |",
           f"| **random forest (41 features)** | **{rf41.val_acc:.2%}** | **{rf41.val_logloss:.4f}** | "
           "bagging control added here |",
           f"| decision tree (unbounded depth, leaf>=36) | {tree_same_leaf.val_acc:.2%} | "
           f"{tree_same_leaf.val_logloss:.4f} | single tree under forest conditions |",
           f"| decision tree (best {best['decision tree'].setting}) | {best['decision tree'].val_acc:.2%} | "
           f"{best['decision tree'].val_logloss:.4f} | selected on OOF |",
           f"| naive Bayes (best {best['naive Bayes'].setting}) | {best['naive Bayes'].val_acc:.2%} | "
           f"{best['naive Bayes'].val_logloss:.4f} | selected on OOF |"]

    md += ["", "## 4. Decision tree feature importance (top 10)", "",
           "| rank | feature | importance |", "|---:|---|---:|"]
    for i, (name, v) in enumerate(imp.head(10).items(), 1):
        md.append(f"| {i} | `{name}` | {v:.4f} |")
    report = OUT / "BASIC_MODELS.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"\n[written] {OUT/'metrics.csv'}\n[written] {report}")

    # ---- 6. figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11,
                             "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
                             "axes.spines.top": False, "axes.spines.right": False})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
        t = df[df.model.eq("decision tree")]
        xs = [s.replace("max_depth=", "") for s in t.setting]
        a1.plot(xs, t.train_acc * 100, "o-", color="#c05621", label="train")
        a1.plot(xs, t.val_acc * 100, "o-", color="#2b6cb0", label="validation")
        a1.set_xlabel("max_depth (leaf floor 36 matches)")
        a1.set_ylabel("accuracy, %")
        a1.set_title("Decision tree: deeper fits the training set harder")
        a1.legend(frameon=False, fontsize=9.5)
        a1.grid(axis="y", color="#e6e6e6"); a1.set_axisbelow(True)

        n = df[df.model.eq("naive Bayes")]
        a2.plot([s.split("=")[1] for s in n.setting], n.val_logloss, "o-", color="#2b6cb0",
                label="val log loss")
        a2.plot([s.split("=")[1] for s in n.setting], n.val_ece, "s--", color="#c05621",
                label="val ECE")
        a2.axhline(0.6338, color="#8a8a8a", linestyle=":", linewidth=1.2,
                   label="enhanced logistic regression log loss")
        a2.set_xlabel("var_smoothing")
        a2.set_title("Naive Bayes: overconfident")
        a2.legend(frameon=False, fontsize=9.5)
        a2.grid(axis="y", color="#e6e6e6"); a2.set_axisbelow(True)
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "basic_models.png")
        plt.close(fig)
        print(f"[written] {FIG/'basic_models.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"[skip figure] {e}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
