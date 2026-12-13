import importlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from scripts.features.basic_team_features import normalize_team
from scripts.core.match_splits_and_metrics import ROOT
from scripts.training import train_release_models as release, train_mlp as mlp, train_basic_models as basic

MODEL_DIR = ROOT / 'models'
EXPERIMENTS = ROOT / 'reports/model_experiments'
PRIMARY_MODELS = ('logistic_regression_enhanced', 'knn', 'random_forest_41', 'lightgbm_enhanced', 'mlp')
BASELINE_MODELS = ('logistic_regression', 'linear_svm', 'adaboost', 'lightgbm_basic',
                   'lightgbm_roster_map', 'bradley_terry', 'bradley_terry_context',
                   'naive_bayes', 'naive_bayes_default', 'decision_tree',
                   'rolling_elo', 'frozen_elo')
LABELS = {
    'random_forest_31': 'random forest (31 features)', 'logistic_regression_enhanced': 'enhanced logistic regression',
    'logistic_regression': 'logistic regression', 'linear_svm': 'linear SVM',
    'adaboost': 'AdaBoost', 'lightgbm_basic': 'LightGBM (basic features)',
    'lightgbm_roster_map': 'LightGBM (roster and map features)', 'lightgbm_enhanced': 'LightGBM (enhanced features)',
    'bradley_terry': 'Bradley-Terry (teams)', 'bradley_terry_context': 'Bradley-Terry (with pre-match features)',
    'mlp': 'MLP', 'naive_bayes': 'naive Bayes (tuned on OOF)',
    'naive_bayes_default': 'naive Bayes (default parameters)', 'decision_tree': 'decision tree',
    'random_forest_41': 'random forest (41 features)', 'knn': 'KNN',
    'rolling_elo': 'rolling Elo baseline', 'frozen_elo': 'frozen Elo baseline (K=32)',
}


def model_names(choice):
    if choice == 'all':
        return PRIMARY_MODELS
    if choice == 'all-variants':
        return tuple(LABELS)
    if choice not in LABELS:
        raise ValueError(f'Unknown model: {choice}')
    return (choice,)


def legacy_modules():
    # Imported functions accept feature frames; training entry points are separate.
    return tuple(importlib.import_module('scripts.model_families.' + n)
                 for n in ('train_baseline_models', 'train_logistic_regression', 'optimize_logistic_regression_enhanced'))


def locked_settings():
    historical = json.loads((EXPERIMENTS / 'logistic_regression_enhanced_clean_v2/families/selection.json').read_text())['selected']
    basic_scores = pd.read_csv(ROOT / 'reports/basic_models/metrics.csv')
    best = {name: group.loc[group.oof_logloss.idxmin(), 'setting']
            for name, group in basic_scores.groupby('model')}
    knn_scores = pd.read_csv(ROOT / 'reports/four_models/knn_sweep.csv')
    mlp_key = json.loads((ROOT / 'reports/neural_models/mlp_metrics.json').read_text(encoding='utf8'))['selected']['key']
    return dict(historical=historical, tree_depth=int(best['decision tree'].split('=')[1]),
                nb_smoothing=float(best['naive Bayes'].split('=')[1]),
                knn_k=int(knn_scores.loc[knn_scores.oof_logloss.idxmin(), 'k']), mlp_key=mlp_key)


def fit_model(name, train, settings):
    if name in ('random_forest_31', 'logistic_regression_enhanced'):
        return dict(backend='release', bundle=joblib.load(model_path(name)))
    if name == 'rolling_elo':
        return dict(backend='rolling_elo')
    if name == 'frozen_elo':
        ratings = {}
        for a, b, won in train[['team1', 'team2', 'team1_won']].itertuples(index=False, name=None):
            a, b = normalize_team(a), normalize_team(b)
            ra, rb = ratings.get(a, 1500.), ratings.get(b, 1500.)
            expected = 1/(1+10**((rb-ra)/400))
            ratings[a], ratings[b] = ra+32*(won-expected), rb-32*(won-expected)
        return dict(backend='frozen_elo', ratings=ratings)
    x = release.design(train)
    y, w = train.team1_won.to_numpy(), release.weights(train)
    if name == 'mlp':
        cfg = next(c for c in mlp.CANDIDATES if c['key'] == settings['mlp_key'])
        return dict(backend='mlp', bundle=mlp.fit(x.to_numpy(), y, w, list(x), cfg))
    if name in ('naive_bayes', 'naive_bayes_default', 'decision_tree', 'random_forest_41', 'knn'):
        scaler = None
        if name.startswith('naive_bayes'):
            estimator = basic.fit_gnb(x.to_numpy(), y, w,
                                     smoothing=settings['nb_smoothing'] if name == 'naive_bayes' else 1e-9)
        elif name == 'decision_tree':
            estimator = basic.fit_tree(x.to_numpy(), y, w, depth=settings['tree_depth'])
        elif name == 'random_forest_41':
            estimator = basic.fit_rf(x.to_numpy(), y, w)
        else:
            both = np.vstack([x, -x])
            scaler = StandardScaler().fit(both)
            estimator = KNeighborsClassifier(n_neighbors=settings['knn_k'], weights='uniform', n_jobs=1)
            estimator.fit(scaler.transform(both), np.r_[y, 1-y])
        return dict(backend='design_classifier', estimator=estimator, scaler=scaler, columns=list(x))
    first, second, enhanced = legacy_modules()
    params = settings['historical'][name]
    if name in ('logistic_regression', 'linear_svm', 'adaboost'):
        return dict(backend='legacy_random_forest_31', bundle=first.fit_model(name, params, train))
    if name == 'lightgbm_enhanced':
        bundle = enhanced.train_model(enhanced.design(train), train, 'trees', params['n_estimators'])
        bundle['temperature'] = params['mult']
        return dict(backend='legacy_schedule', bundle=bundle)
    columns = {'lightgbm_basic': second.P0, 'lightgbm_roster_map': second.FULL,
               'bradley_terry': [], 'bradley_terry_context': second.CONTEXT}[name]
    kind = 'lightgbm' if name.startswith('lightgbm') else 'bt'
    return dict(backend='legacy_logistic_regression_enhanced', bundle=second.fit(train, kind, columns, params))


def probabilities(model, rows):
    backend = model['backend']
    if backend == 'release':
        return release.predict(model['bundle'], rows)
    if backend == 'mlp':
        return mlp.predict(model['bundle'], rows)
    if backend == 'rolling_elo':
        return 1/(1+10**(-rows.diff_elo.to_numpy()/400))
    if backend == 'frozen_elo':
        ratings = model['ratings']
        return np.array([1/(1+10**((ratings.get(normalize_team(b), 1500.)-
                                   ratings.get(normalize_team(a), 1500.))/400))
                         for a, b in rows[['team1', 'team2']].itertuples(index=False, name=None)])
    if backend == 'design_classifier':
        x = release.design(rows)
        if list(x) != model['columns']:
            raise ValueError('Feature schema changed')
        x = x.to_numpy()
        if model['scaler'] is not None:
            x = model['scaler'].transform(x)
        return model['estimator'].predict_proba(x)[:, 1]
    first, second, enhanced = legacy_modules()
    if backend == 'legacy_random_forest_31':
        return first.predict(model['bundle'], rows)
    if backend == 'legacy_logistic_regression_enhanced':
        return second.predict(model['bundle'], rows)
    if backend == 'legacy_schedule':
        return enhanced.probabilities(model['bundle'], enhanced.design(rows))
    raise ValueError(f'Unknown model backend: {backend}')


def model_dir(name):
    """Primary models live in models/<name>; comparison baselines in models/baselines/<name>."""
    if name not in LABELS:
        raise ValueError(f'Unknown model: {name}')
    return MODEL_DIR / name if name not in BASELINE_MODELS else MODEL_DIR / 'baselines' / name


def model_path(name):
    return model_dir(name) / 'model.joblib'


def load_model(name):
    if name not in LABELS:
        raise ValueError(f'Unknown model: {name}')
    if name in ('random_forest_31', 'logistic_regression_enhanced', 'rolling_elo'):
        return fit_model(name, None, None)
    path = model_path(name)
    if not path.is_file():
        raise FileNotFoundError('Run python -B -m scripts.evaluation.evaluate_confidence first to build model weights')
    return joblib.load(path)
