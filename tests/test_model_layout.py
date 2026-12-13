"""Validate model discovery and the reorganized delivery artifacts."""
import json
import unittest

import pandas as pd

from scripts.core.match_splits_and_metrics import ROOT, csv_checksum
from scripts.training.model_registry import BASELINE_MODELS, LABELS, PRIMARY_MODELS, model_names, model_path


class ModelLayoutTests(unittest.TestCase):
    def test_catalog_has_all_variants_and_fusions(self):
        catalog = pd.read_csv(ROOT/'models/index.csv')
        self.assertTrue(catalog.model.is_unique)
        self.assertEqual(set(catalog.model), set(LABELS) | {
            'lstm', 'logistic_regression_lstm_fusion', 'four_model_fusion'})
        for row in catalog.itertuples():
            folder = ROOT/row.directory
            metadata = json.loads((folder/'metadata.json').read_text(encoding='utf8'))
            metrics = pd.read_csv(folder/'metrics.csv')
            self.assertEqual(set(metrics.split), {'val', 'test'})
            self.assertEqual(set(metrics.model), {row.model})
            self.assertEqual(metadata['metrics_source_sha256'], csv_checksum(ROOT/metadata['metrics_source']))
            if 'weights' in metadata:
                self.assertEqual(metadata['weights_sha256'], csv_checksum(ROOT/metadata['weights']))
            else:
                recipe = json.loads((ROOT/metadata['recipe']).read_text())
                self.assertAlmostEqual(sum(recipe['weights']), 1.)
                self.assertTrue(recipe['filter_after_fusion'])

    def test_paths_use_model_names_and_reject_unknown_models(self):
        for name in model_names('all-variants'):
            prefix = 'models/baselines' if name in BASELINE_MODELS else 'models'
            self.assertEqual(model_path(name), ROOT/prefix/name/'model.joblib')
            self.assertTrue(model_path(name).is_file())
        with self.assertRaises(ValueError):
            model_path('../outside')

    def test_baselines_are_not_in_the_primary_model_set(self):
        self.assertFalse(set(BASELINE_MODELS) & set(PRIMARY_MODELS))
        self.assertEqual(set(LABELS), set(PRIMARY_MODELS) | set(BASELINE_MODELS) | {
            'random_forest_31'})
