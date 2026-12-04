"""End-to-end regression test for the checkpoint-only report."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import v9_significance_review as review


def write_checkpoint(path, variant, n, n_failures):
    observed = json.dumps({variant: {'value': .6, 'number_evaluated_samples': 30}})
    scores = np.full((review.DRAWS, 1), np.nan)
    scores[:n] = .5
    scores[:n_failures] = np.inf
    if n == 11:
        scores[:10] = .7
    done = ~np.isnan(scores)
    failed = np.isinf(scores)
    imported = np.zeros_like(done)
    checksum = hashlib.sha256(
        observed.encode() + scores.tobytes() + failed.tobytes()
        + done.tobytes() + imported.tobytes()
    ).hexdigest()
    np.savez_compressed(path, observed=observed, scores=scores, done=done,
                        failures=failed, imported=imported, checksum=checksum)


class ReviewTests(unittest.TestCase):
    def test_mixed_checkpoints_publish(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'original'
            plan = []
            draws = [(199, 0), (11, 0), None, (199, 0), (20, 0), (23, 10)]
            for i, (test_id, saved) in enumerate(zip(review.FOCUS, draws, strict=True)):
                batch, target, mode, size, variant = test_id.split('__')
                batch = f'{batch}__{target}'
                part = i % 3 + 1
                plan.append(dict(test_id=test_id, worker=part, batch=batch, target=target,
                                 mode=mode, size=size, variant=variant, reference_statistic=.6,
                                 reference_number_evaluated_samples=30, test_family='eeg_classification'))
                folder = root / f'part{part}'
                for child in ['sources', 'states', 'null_schemes']:
                    (folder / child).mkdir(parents=True, exist_ok=True)
                if saved is not None:
                    write_checkpoint(folder / 'states' / f'{batch}__{mode}__{size}.npz', variant, *saved)
                    (folder / 'sources' / f'{batch}.json').write_text('{"sha256":"source"}')
                    (folder / 'null_schemes' / f'{batch}.json').write_text('{"scheme":"fixture"}')
            protocol = {
                'version': 'v9_practical_199_v1', 'permutations': 199, 'seed': 20261201,
                'minimum_blocks': 10, 'base_revision': '19d3059a05ddf8a808ba17c9cd1a49ec0b6a0d41',
                'code_sha256': review.RUNNER_HASHES, 'plan_sha256': review.plan_digest(plan),
                'scientific_versions': {
                    'numpy': '2.2.6', 'pandas': '2.2.3', 'scipy': '1.15.3', 'scikit-learn': '1.7.2',
                },
            }
            for part in (1, 2, 3):
                (root / f'part{part}' / 'protocol.json').write_text(json.dumps(protocol))
                (root / f'part{part}' / 'plan.json').write_text(json.dumps(plan))
            before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            output = root.parent / 'review'
            with patch.object(review, 'FAMILIES', {'eeg_classification': 6}):
                focus, receipt = review.publish(root, output)
                self.assertEqual(before, {p: p.read_bytes() for p in before})
                self.assertEqual(receipt['n_new_model_fits'], 0)
                self.assertEqual(receipt['focused_family_size'], 6)
                self.assertEqual(focus[0]['focused_holm_p'], .03)
                self.assertEqual(focus[3]['focused_holm_p'], .03)
                self.assertEqual(focus[1]['raw_p_lower_bound'], .055)
                self.assertIn('no saved checkpoint', focus[2]['status'])
                self.assertTrue(focus[4]['status'].startswith('Incomplete'))
                self.assertEqual(focus[5]['failed_shuffles'], 10)
                self.assertEqual(focus[5]['successful_shuffles_at_or_above_observed'], 0)
                self.assertIn('Inconclusive', focus[5]['focused_decision'])
                with (output / 'focused_results.csv').open() as file:
                    saved = list(csv.DictReader(file))
                for i in (1, 2, 4, 5):
                    self.assertEqual(saved[i]['raw_p'], '')
                    self.assertEqual(saved[i]['focused_holm_p'], '')
                checkpoint = next((root / 'part3/states').glob('*__40.npz'))
                checkpoint.write_bytes(b'invalid')
                repaired, _ = review.publish(root, output)
                self.assertIn('could not be verified', repaired[5]['status'])


if __name__ == '__main__':
    unittest.main()
