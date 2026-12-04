"""Audit saved v9 permutation checkpoints without recomputing any models."""
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


ALPHA = .05
DRAWS = 199
RUNNER_HASHES = {
    'v9_significance_practical.py': '88a74247895ae48aa6484c52c9e7e3b890c4b7f3870725e4fc82922b72aaa1cb',
    'v9_significance.py': '8568eb0d2bb2adfd1fe4425dd5607f87e2cd39e43c148d411f8086b16826a5a9',
    'v9_significance_core.py': 'f752bf6503994909de69fc0edf674895c2b9215c9a9fcd1831d03819565968c0',
}
FAMILIES = {
    'eeg_classification': 294, 'pre_onset_diagnostic': 151,
    'independent_or_paired_non_eeg': 112, 'eeg_regression': 36,
}

# Defined by the scientific question, holdout, and averaging rule. The two
# identity results are distinct configurations. Both count in the focused family.
FOCUS = {
    **{
        f'teco_sentiment_unseen_readers__{target}__reader__40__fixed_eeg': label
        for target, label in [
            ('sentiment_binary', 'Positive versus negative · preset EEG · unseen readers · exact40'),
            ('neutral_nonneutral', 'Neutral versus nonneutral · preset EEG · unseen readers · exact40'),
            ('sentiment_three_class', 'Three-class sentiment · preset EEG · unseen readers · exact40'),
        ]
    },
    'teco_other_targets__fixation_200__reader__40__fixed_eeg':
        'Fixation duration at 200 ms · preset EEG · unseen readers · exact40',
    'teco_other_targets__reader_identity__sentence__max40__fixed_eeg':
        'Reader identity · preset EEG · unseen sentences · Max40',
    'teco_other_targets__reader_identity__sentence__40__selected_eeg':
        'Reader identity · selected EEG · unseen sentences · exact40',
}


def read_json(path):
    return json.loads(path.read_text())


def plan_digest(plan):
    data = json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def verified_plan(root):
    protocols = [read_json(root / f'part{i}' / 'protocol.json') for i in (1, 2, 3)]
    plans = [read_json(root / f'part{i}' / 'plan.json') for i in (1, 2, 3)]
    protocol, plan = protocols[0], plans[0]
    if any(value != protocol for value in protocols) or any(value != plan for value in plans):
        raise ValueError('The three parts have different protocols or plans.')
    expected = {
        'version': 'v9_practical_199_v1', 'permutations': DRAWS, 'seed': 20261201,
        'minimum_blocks': 10, 'base_revision': '19d3059a05ddf8a808ba17c9cd1a49ec0b6a0d41',
        'code_sha256': RUNNER_HASHES, 'plan_sha256': plan_digest(plan),
        'scientific_versions': {
            'numpy': '2.2.6', 'pandas': '2.2.3', 'scipy': '1.15.3', 'scikit-learn': '1.7.2',
        },
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f'Unexpected original run protocol field: {key}')
    ids = {row['test_id'] for row in plan}
    if len(ids) != len(plan) or not FOCUS.keys() <= ids:
        raise ValueError('The original experiment inventory is missing rows or contains duplicates.')
    if Counter(row['test_family'] for row in plan) != FAMILIES:
        raise ValueError('Unexpected original correction family sizes.')
    return plan, protocol


def read_checkpoint(path, rows):
    with np.load(path, allow_pickle=False) as data:
        observed_text = str(data['observed'])
        scores, failed, done, imported = (
            data[name] for name in ('scores', 'failures', 'done', 'imported')
        )
        checksum = hashlib.sha256(
            observed_text.encode() + scores.tobytes() + failed.tobytes()
            + done.tobytes() + imported.tobytes()
        ).hexdigest()
        if checksum != str(data['checksum']):
            raise ValueError('Checkpoint checksum mismatch.')
    if any(a.shape != (DRAWS, len(rows)) for a in (scores, failed, done, imported)):
        raise ValueError('Unexpected checkpoint shape.')
    if scores.dtype != np.float64 or any(a.dtype != bool for a in (failed, done, imported)):
        raise ValueError('Unexpected checkpoint types.')
    if not np.array_equal(failed, done & np.isposinf(scores)):
        raise ValueError('Failure flags and null scores disagree.')
    if np.any(done & ~failed & ~np.isfinite(scores)) or np.any(imported & ~done):
        raise ValueError('Invalid checkpoint slots.')
    observed = json.loads(observed_text)
    if set(observed) != {row['variant'] for row in rows}:
        raise ValueError('Observed fits differ from the planned variants.')
    return observed, scores, failed, done, imported, checksum


def matches(value, reference):
    return value is not None and reference is not None and math.isclose(
        value, reference, abs_tol=1e-8, rel_tol=0
    )


def evaluate_saved(row, item, scores, failed, done, imported, has_scheme):
    observed = item['value']
    count = item['number_evaluated_samples']
    result = {
        'verified_observed_statistic': observed,
        'verified_sample_count': count,
        'saved_shuffles': int(done.sum()),
        'saved_imported_shuffles': int(imported.sum()),
        'failed_shuffles': int(failed.sum()),
    }
    if not matches(observed, row['reference_statistic']) or not matches(
        count, row['reference_number_evaluated_samples']
    ):
        return dict(result, status='Not tested — score or sample count did not reproduce',
                    note=item.get('failure', ''))
    if not has_scheme:
        return dict(result, status='Not tested — no eligible shuffle scheme')
    used = int(done.sum())
    if not np.array_equal(done, np.arange(DRAWS) < used):
        raise ValueError('Saved draws are not a consecutive prefix.')
    valid = done & ~failed
    exceedances = int(np.count_nonzero(scores[valid] >= observed - 1e-12))
    result['successful_shuffles_at_or_above_observed'] = exceedances
    if failed.any():
        return dict(result, status='Inconclusive — shuffle fits failed',
                    note='No p-value reported for this checkpoint.')
    if used == DRAWS:
        p = (exceedances + 1) / (DRAWS + 1)
        return dict(result, status='Tested — raw p < .05' if p < ALPHA else
                    'Tested — raw p ≥ .05', raw_p=p)
    # With all remaining draws below the observed score, this is the minimum
    # possible completed p. The original stopping rule is decision-preserving.
    lower = (exceedances + 1) / (DRAWS + 1)
    if lower > ALPHA:
        return dict(result, status='Tested — raw p > .05 (early stop)', raw_p_lower_bound=lower)
    return dict(result, status='Incomplete — paused before a decision')


def apply_focused_holm(results):
    focus = [results[key] for key in FOCUS]
    # Early-stopped, failed or missing cases contribute 1 internally. They remain
    # in the denominator, and their exact p and adjusted p stay blank.
    ordered = sorted(focus, key=lambda row: row.get('raw_p', 1.))
    adjusted = 0.
    for index, row in enumerate(ordered):
        label = FOCUS[row['test_id']]
        row['focused_question'] = label
        adjusted = min(1., max(adjusted, row.get('raw_p', 1.) * (len(focus) - index)))
        if 'raw_p' in row:
            row['focused_holm_p'] = adjusted
            row['focused_decision'] = (
                'Passes focused Holm at .05 (exploratory)' if adjusted <= ALPHA
                else 'Tested — does not pass focused Holm'
            )
        elif 'raw_p_lower_bound' in row:
            row['focused_decision'] = 'Tested — does not pass focused Holm (raw p bound)'
        else:
            row['focused_decision'] = row['status']
    return focus


def audit(root):
    plan, protocol = verified_plan(root)
    jobs = defaultdict(list)
    results = {}
    for row in plan:
        results[row['test_id']] = {
            field: row[field] for field in (
                'test_id', 'target', 'batch', 'mode', 'size', 'variant', 'test_family',
                'reference_statistic', 'reference_number_evaluated_samples',
            )
        }
        results[row['test_id']]['metric'] = (
            'MAE improvement over dummy' if row['test_family'] == 'eeg_regression'
            else 'Balanced accuracy'
        )
        if row['worker']:
            jobs[(row['worker'], row['batch'], row['mode'], row['size'])].append(row)
        else:
            results[row['test_id']]['status'] = (
                'Unavailable in original experiment' if row['scope'] == 'not_available'
                else 'Not tested — outside original permutation scope'
            )

    sources = {}
    audited = {}
    for part in (1, 2, 3):
        for marker_path in sorted((root / f'part{part}' / 'sources').glob('*.json')):
            marker = read_json(marker_path)
            previous = sources.setdefault(marker_path.stem, marker)
            if previous != marker:
                raise ValueError(f'Workers saved different source signatures for {marker_path.stem}.')
    for (part, batch, mode, size), rows in jobs.items():
        part_dir = root / f'part{part}'
        path = part_dir / 'states' / f'{batch}__{mode}__{size}.npz'
        if not path.is_file():
            for row in rows:
                results[row['test_id']]['status'] = 'Not tested — no saved checkpoint'
            continue
        try:
            if not (part_dir / 'sources' / f'{batch}.json').is_file():
                raise ValueError('Missing source signature for this checkpoint.')
            observed, scores, failed, done, imported, checksum = read_checkpoint(path, rows)
            has_scheme = (part_dir / 'null_schemes' / f'{batch}.json').is_file()
            if done.any() and not has_scheme:
                raise ValueError('Shuffles were saved without a verified scheme record.')
            updates = [
                evaluate_saved(row, observed[row['variant']], scores[:, j], failed[:, j],
                               done[:, j], imported[:, j], has_scheme)
                for j, row in enumerate(rows)
            ]
        except (ValueError, OSError, KeyError, EOFError, BadZipFile) as error:
            updates = [dict(status='Inconclusive — checkpoint could not be verified',
                            note=str(error)) for row in rows]
        else:
            audited[str(path.relative_to(root))] = checksum
        for row, update in zip(rows, updates, strict=True):
            results[row['test_id']].update(update)

    focus = apply_focused_holm(results)
    manifest = {
        'n_new_model_fits': 0, 'n_new_shuffles': 0, 'original_protocol': protocol,
        'checkpoint_checksums': audited, 'focused_test_ids': list(FOCUS),
        'focused_family_size': len(FOCUS), 'scope': 'Retrospective exploratory follow-up',
        'raw_p_rule': 'Report exact Monte Carlo p only for 199 saved draws with zero failures.',
        'focused_holm_rule': 'Use only the fixed six-result family. Cases without exact p use 1 internally.',
        'broad_holm_rule': 'No broad Holm decision is issued because the .005 resolution is insufficient.',
        'status_counts': dict(Counter(row['status'] for row in results.values())),
    }
    return focus, list(results.values()), manifest


def atomic_write(path, write):
    with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent,
                            prefix=f'.{path.name}.', delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            write(temp)
            temp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def write_csv(path, rows, leading):
    fields = list(dict.fromkeys([*leading, *(key for row in rows for key in row)]))

    def fill(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, fill)


def publish(root, output):
    focus, full, manifest = audit(root)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'focused_results.csv', focus, [
        'focused_question', 'reference_statistic', 'status', 'raw_p', 'raw_p_lower_bound',
        'focused_holm_p', 'focused_decision', 'saved_shuffles', 'failed_shuffles',
    ])
    write_csv(output / 'all_saved_results.csv', full, [
        'target', 'mode', 'size', 'variant', 'metric', 'reference_statistic',
        'status', 'raw_p', 'raw_p_lower_bound', 'saved_shuffles', 'failed_shuffles',
    ])
    atomic_write(output / 'review_manifest.json', lambda f: json.dump(manifest, f, indent=2))
    return focus, manifest
