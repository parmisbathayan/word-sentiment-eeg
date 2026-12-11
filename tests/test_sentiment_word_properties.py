from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sentiment_averaging_experiments as experiments
import sentiment_averaging_inputs as inputs


class SentimentWordProperties(unittest.TestCase):
    def test_prepare_keeps_alternate_tokens_and_missing_properties(self):
        meta = pd.DataFrame({
            'dataset': ['teco'] * 4, 'task': ['task1'] * 4, 'subject': ['a', 'b', 'b', 'c'],
            'event_id': ['first', 'variant', 'repeated', 'unknown'], 'sentence_position': [0, 0, 1, 2],
            'sentence_key': ['s0', 's0', 's1', 's2'], 'word_index': [2, 2, 1, 0],
            'word': ['other', 'different', 'different', ''],
            'word_length': [5, np.nan, 9, ''], 'relative_word_position': [.5, np.inf, .25, np.nan],
            'word_position_ordinal': [2, 2, 1, np.nan], 'sentence_length': [5, 5, 5, np.nan],
            'onset_sample_sentence_0based': [10] * 4, 'signal_sha256': ['a', 'b', 'c', 'd'],
            'epoch_file': ['x'] * 4, 'epoch_row': range(4),
            'lexical_class': ['positive'] * 4, 'contextual_word_class': ['positive'] * 4,
            'contextual_wider': ['positive'] * 4, 'source_sentence': ['positive'] * 4,
        })
        post, pre = np.ones((4, 48)), np.ones((4, 12))
        labels = pd.DataFrame({name: ['positive', 'positive', 'positive', 'negative']
                               for name in inputs.baseline.SENTIMENT})
        with TemporaryDirectory() as folder, patch.object(inputs.original.old, 'load_cached',
                return_value=(meta, post, pre, {})), patch.object(inputs.baseline, 'label_sources',
                return_value=(labels, {})), patch.object(inputs, 'contextual_and_sentence',
                side_effect=lambda _, rows: rows):
            root = Path(folder)
            rows, prepared = inputs.load_inputs(root, root / 'out', initialize=True)
        self.assertEqual(rows.event_id.tolist(), meta.event_id.tolist())
        np.testing.assert_array_equal(prepared['post'], post)
        np.testing.assert_array_equal(prepared['pre'], pre)
        values = prepared['nuisance']
        np.testing.assert_allclose(values[:3, 2], np.log1p([1, 2, 2]))
        np.testing.assert_allclose(values[1, [1, 3]], [9, .5])
        self.assertTrue(np.isnan(values[-1, 1:]).all())

    def test_residualization_uses_only_training_medians(self):
        columns = np.array([[1., 2.], [1., 8.], [1., np.nan], [1., 900.]])
        train = np.arange(3).reshape(-1, 1)
        adjusted, (_, medians, beta) = experiments.fit_word_residuals(
            columns, train, np.array([[4.], [16.], [10.]]))
        np.testing.assert_allclose(medians, [1, 5])
        np.testing.assert_allclose(beta.ravel(), [0., 2.], atol=1e-12)
        np.testing.assert_allclose(adjusted, 0., atol=1e-12)
        with self.assertRaises(experiments.MissingWordProperties):
            experiments.fit_word_residuals(columns, [[2]], np.ones((1, 1)))
