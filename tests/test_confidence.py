import unittest

import numpy as np
import pandas as pd

from scripts.core.confidence import decisions, summarize, accuracy_interval


class ConfidenceTests(unittest.TestCase):
    def test_primary_models_include_knn_instead_of_svm(self):
        from scripts.training.model_registry import model_names
        self.assertEqual(model_names('all'), ('logistic_regression_enhanced', 'knn', 'random_forest_41', 'lightgbm_enhanced', 'mlp'))
        self.assertNotIn('linear_svm', model_names('all'))
        self.assertIn('linear_svm', model_names('all-variants'))

    def test_symmetric_inclusive_boundary_and_abstention(self):
        result = decisions([.72, .55, .35, .4, .6, .5])
        self.assertEqual(result.accepted.tolist(), [True, False, True, True, True, False])
        self.assertEqual(result.predicted_team.dropna().tolist(), [1, 2, 2, 1])
        self.assertTrue(result.loc[~result.accepted, 'predicted_team'].isna().all())
        self.assertEqual(result.decision.tolist(), ['predict', 'abstain', 'predict', 'predict', 'predict', 'abstain'])

    def test_invalid_probabilities_and_thresholds(self):
        for values in ([np.nan], [np.inf], [-.01], [1.01], [[.6]]):
            with self.assertRaises(ValueError):
                decisions(values)
        for threshold in (.49, 1.01, np.nan):
            with self.assertRaises(ValueError):
                decisions([.7], threshold)

    def test_labels_cannot_affect_selection(self):
        p = [.7, .55, .3]
        a, b = summarize(p, [1, 0, 0]), summarize(p, [0, 1, 1])
        self.assertEqual(a['coverage'], b['coverage'])
        self.assertEqual(a['selected']['n'], b['selected']['n'])
        self.assertEqual(a['selected']['accuracy'], 1.)
        self.assertEqual(b['selected']['accuracy'], 0.)

    def test_no_accepted_predictions_is_not_zero_accuracy(self):
        result = summarize([.51, .49], [1, 0])
        self.assertEqual(result['coverage'], 0.)
        self.assertIsNone(result['selected']['accuracy'])
        self.assertEqual(accuracy_interval([.51], [1], ['2026-01-01']), [None, None])

    def test_csv_preserves_blank_winner_for_abstentions(self):
        from io import StringIO
        frame = pd.read_csv(StringIO(decisions([.55, .7, .3]).to_csv(index=False)))
        self.assertTrue(pd.isna(frame.predicted_team.iloc[0]))
        self.assertEqual(frame.predicted_team.iloc[1:].tolist(), [1., 2.])

    def test_swapping_teams_preserves_acceptance(self):
        p = np.array([.05, .2, .38, .48, .55, .7, .95])
        a, b = decisions(p), decisions(1-p)
        np.testing.assert_array_equal(a.accepted, b.accepted)
        np.testing.assert_allclose(a.confidence, b.confidence)
        np.testing.assert_array_equal(a.predicted_team[a.accepted].astype(int),
                                      3-b.predicted_team[b.accepted].astype(int))

    def test_archive_team_names_are_metadata_not_probabilities(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.evaluation import evaluate_confidence as evaluation
        with TemporaryDirectory() as folder:
            root = Path(folder)
            val = pd.DataFrame({'match_id': [1, 2], 'team1_won': [1, 0],
                                'date': pd.to_datetime(['2026-01-01', '2026-01-02'])})
            frame = val.assign(team1=['Alpha', 'Beta'], team2=['Gamma', 'Delta'],
                               fold=0, candidate=[.7, .4])
            for group in ('stacking', 'stacking_broad'):
                path = root/'reports'/group
                path.mkdir(parents=True)
                frame.to_csv(path/'validation_predictions.csv', index=False)
            with patch.object(evaluation, 'EXPERIMENTS', root/'reports'), patch.object(evaluation, 'ROOT', root), \
                    patch.object(evaluation, 'OUT', root):
                self.assertEqual(evaluation.archive_results(val), 2)
            result = pd.read_csv(root/'archived_validation.csv')
            self.assertTrue(result.model.eq('candidate').all())


if __name__ == '__main__':
    unittest.main()
