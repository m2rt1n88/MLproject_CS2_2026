from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.core.match_splits_and_metrics import ROOT
from scripts.training.train_release_models import design, partition

K = 135
CHUNK = 400
TIE_ATOL = 1e-12
AGREEMENT_ATOL = 1e-9
OUT = ROOT / "reports/knn_check/validation.json"


# ---------------------------------------------------------------- distance
def distance_matrix(train: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances, shape (n_query, n_train)."""
    q2 = (query ** 2).sum(axis=1)[:, None]
    t2 = (train ** 2).sum(axis=1)[None, :]
    d2 = q2 + t2 - 2.0 * (query @ train.T)
    return np.sqrt(np.maximum(d2, 0.0))       # cancellation in the expansion can leave d^2 slightly negative


# ---------------------------------------------------------------- neighbours and vote
def predict_proba(train, labels, query, k=K, chunk=CHUNK):
    """Return (positive-class probability, tie flag)."""
    proba = np.empty(len(query), dtype=float)
    tied = np.zeros(len(query), dtype=bool)
    for start in range(0, len(query), chunk):
        block = slice(start, start + chunk)
        dist = distance_matrix(train, query[block])
        edge = np.partition(dist, [k - 1, k], axis=1)[:, k - 1:k + 1]
        tied[block] = np.isclose(edge[:, 0], edge[:, 1], rtol=0, atol=TIE_ATOL)
        nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
        proba[block] = labels[nearest].mean(axis=1)
    return proba, tied


def scores(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "acc": float(((p > .5) == y).mean()),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }


def main() -> None:
    train, val = partition("train"), partition("val")
    Xtr, Xva = design(train).to_numpy(float), design(val).to_numpy(float)
    ytr, yva = train.team1_won.to_numpy(), val.team1_won.to_numpy()

    both, yb = np.vstack([Xtr, -Xtr]), np.r_[ytr, 1 - ytr]   # mirror augmentation: negated features swap the teams
    scaler = StandardScaler().fit(both)
    Ztr, Zva = scaler.transform(both), scaler.transform(Xva)

    reference, tied = predict_proba(Ztr, yb, Zva)
    fitted = KNeighborsClassifier(n_neighbors=K, weights="uniform", algorithm="brute", n_jobs=1)
    sklearn_p = fitted.fit(Ztr, yb).predict_proba(Zva)[:, 1]

    # Without distance ties the two implementations must agree bit for bit, else the reference is wrong
    gap = np.abs(reference - sklearn_p)
    distinct = ~tied
    worst = float(gap[distinct].max()) if distinct.any() else 0.0
    if worst > AGREEMENT_ATOL:
        raise SystemExit(f"reference disagrees with sklearn on distance-distinct queries: max diff {worst:.3e}")

    unique = len(np.unique(both, axis=0))
    zero_rows = int((np.abs(both).sum(axis=1) == 0).sum())
    cold = np.abs(Xva).sum(axis=1) == 0
    cold_start = {
        "n": int(cold.sum()),
        "reference": float(reference[cold].mean()) if cold.any() else None,
        "sklearn": float(sklearn_p[cold].mean()) if cold.any() else None,
        "observed_rate": float(yva[cold].mean()) if cold.any() else None,
    }

    agreement = pd.DataFrame([
        {"segment": "distinct", "n": int(distinct.sum()), "max_abs_diff": worst},
        {"segment": "tied", "n": int(tied.sum()),
         "max_abs_diff": float(gap[tied].max()) if tied.any() else 0.0},
    ])
    comparison = pd.DataFrame([
        {"model": "reference", **scores(reference, yva)},
        {"model": "sklearn", **scores(sklearn_p, yva)},
    ])

    print(f"train {len(Ztr):,} rows x {Ztr.shape[1]} features (mirrored); {unique:,} unique vectors, "
          f"{len(Ztr) - unique:,} duplicated rows ({zero_rows} all-zero)")
    print(agreement.to_string(index=False))
    print()
    print(comparison.to_string(index=False))
    if cold_start["n"]:
        print(f"\nall-zero val queries {cold_start['n']}: reference {cold_start['reference']:.4f}"
              f" / sklearn {cold_start['sklearn']:.4f} / observed {cold_start['observed_rate']:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "k": K, "features": int(Ztr.shape[1]), "train_rows": len(Ztr),
        "unique_train_vectors": unique, "all_zero_train_rows": zero_rows,
        "agreement": agreement.to_dict("records"),
        "scores": comparison.to_dict("records"),
        "cold_start": cold_start,
    }, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
