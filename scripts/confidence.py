"""Shared abstention policy: keep probabilities, suppress uncertain winner decisions."""
import numpy as np
import pandas as pd

DEFAULT_THRESHOLD = 0.60


def decisions(probabilities, threshold=DEFAULT_THRESHOLD):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite one-dimensional probabilities in [0, 1]')
    if not np.isfinite(threshold) or not .5 <= threshold <= 1:
        raise ValueError('Confidence threshold must be between 0.5 and 1')
    confidence = np.maximum(p, 1 - p)
    accepted = (confidence >= threshold) & (p != .5)
    winner = pd.array(np.where(p > .5, 1, 2), dtype='Int64')
    winner[~accepted] = pd.NA
    return pd.DataFrame({'p_team1': p, 'confidence': confidence,
                         'accepted': accepted, 'predicted_team': winner,
                         'decision': np.where(accepted, 'predict', 'abstain')})


def summarize(probabilities, labels, threshold=DEFAULT_THRESHOLD):
    result = decisions(probabilities, threshold)
    y = np.asarray(labels)
    if y.shape != (len(result),) or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected one binary label per probability')
    p = result.p_team1.to_numpy()
    keep = result.accepted.to_numpy()
    correct = (p > .5) == y

    def metric(mask):
        n = int(mask.sum())
        if not n:
            return dict(n=0, correct=0, accuracy=None, logloss=None, brier=None)
        q = np.clip(p[mask], 1e-15, 1 - 1e-15)
        return dict(n=n, correct=int(correct[mask].sum()), accuracy=float(correct[mask].mean()),
                    logloss=float(-np.mean(y[mask]*np.log(q)+(1-y[mask])*np.log1p(-q))),
                    brier=float(np.mean((p[mask]-y[mask])**2)))
    return dict(threshold=float(threshold), coverage=float(keep.mean()) if len(keep) else 0.,
                full=metric(np.ones(len(p), dtype=bool)), selected=metric(keep), rejected=metric(~keep))


def accuracy_interval(probabilities, labels, dates, threshold=DEFAULT_THRESHOLD):
    """Day-cluster bootstrap of the fixed accepted subset, not a model-retraining CI."""
    result = decisions(probabilities, threshold)
    mask = result.accepted.to_numpy()
    if not mask.any():
        return [None, None]
    frame = pd.DataFrame({'day': pd.to_datetime(np.asarray(dates)).normalize(),
                          'correct': (result.p_team1.to_numpy() > .5) == np.asarray(labels)})
    daily = frame.loc[mask].groupby('day').correct.agg(['sum', 'size']).to_numpy()
    rng = np.random.default_rng(20261129)
    sampled = daily[rng.integers(len(daily), size=(2000, len(daily)))].sum(axis=1)
    return np.quantile(sampled[:, 0]/sampled[:, 1], [.025, .975]).tolist()
