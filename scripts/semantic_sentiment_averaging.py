"""Compare contextual aspect grouping with random same-sentiment EEG averages."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import analyze_trial_archive as archive
from word_sentiment_eeg.paper_small_checkpoints import ImmutableStore


DATASETS = {
    'teco': ('task1', 'teco_task1_aspects.csv', 2408, 282,
             '307426d5f541c9a06de4574fa456a9cc83fe6b39a1aa82ba42edc6ba6f57cbff'),
    'zuco': ('SR', 'zuco_sr_aspects.csv', 8166, 936,
             '57a3e799f8b8b635e40f2bbdf969a0f279f3fa1a120331932f9e920f4ea4fd4d'),
}
CLASSES = ('negative', 'positive')
KEY = ['sentence_key', 'word_index']
ASPECTS = {'ACTING_CHARACTERS', 'STORY_WRITING', 'AUDIOVISUAL', 'OVERALL_RESPONSE', 'OTHER_UNCLEAR'}
SIZES = (1, 5, 10, 20, 40)
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
OUTPUT_BUDGET = 5_000_000


def read_metadata(path):
    return pd.read_csv(path, keep_default_na=False, dtype={'event_id': str, 'sentence_key': str, 'subject': str})


def verified_file(path, expected):
    actual = archive.file_digest(path)
    if actual != expected:
        raise ValueError(f'Checksum mismatch for {path}')
    return actual


def load_trials(results, annotations, dataset):
    task, filename, expected_trials, expected_occurrences, label_digest = DATASETS[dataset]
    archive_root = results / 'classification_similarity'
    case = archive_root / dataset / task / 'cases/word_agreement__binary__sentence__post__logistic'
    pred_path = case / 'predictions.csv.gz'
    marker = json.loads((case / 'result.json').read_text())
    roster_sha = verified_file(pred_path, marker['checksums'][pred_path.name])
    roster = read_metadata(pred_path)[['event_id', 'subject', 'truth']]
    counts = roster.truth.value_counts().to_dict()
    if (len(roster) != expected_trials or roster.subject.nunique() != 12
            or roster.event_id.duplicated().any() or set(counts) != set(CLASSES)
            or counts != marker['score']['class_counts']):
        raise ValueError(f'{dataset}: unexpected frozen binary roster')

    label_path = annotations / filename
    verified_file(label_path, label_digest)
    labels = read_metadata(label_path)
    if (labels.duplicated(KEY).any() or not labels.polarity.isin(CLASSES).all()
            or not labels.aspect.isin(ASPECTS).all() or not labels.review_status.eq('agent_context_reviewed').all()):
        raise ValueError(f'{dataset}: invalid aspect annotations')
    parts, post, pre, cache_hashes = [], [], [], {}
    for number, (reader, events) in enumerate(roster.groupby('subject', sort=True), 1):
        print(f'{dataset}: read feature cache {number}/12 ({reader})', flush=True)
        cache = archive_root / 'features' / dataset / task / reader
        state = json.loads((cache / 'manifest.json').read_text())
        files = ('events.csv.gz', 'features.npz')
        cache_hashes[reader] = {
            name: verified_file(cache / name, state['checksums'][name]) for name in files
        }
        meta = read_metadata(cache / files[0])
        if (meta.event_id.duplicated().any() or not meta.subject.eq(reader).all()
                or not meta.task.eq(task).all() or not meta.dataset.eq(dataset).all()):
            raise ValueError(f'{dataset}/{reader}: invalid cached metadata')
        indices = pd.Index(meta.event_id).get_indexer(events.event_id)
        if (indices < 0).any():
            raise ValueError(f'{dataset}/{reader}: frozen events missing from cache')
        with np.load(cache / files[1], allow_pickle=False) as arrays:
            positions = arrays['event_id'].astype(str)
            after, before = arrays['post'], arrays['pre']
            if (not np.array_equal(positions, meta.event_id.to_numpy())
                    or after.shape != (len(meta), 48) or before.shape != (len(meta), 12)):
                raise ValueError(f'{dataset}/{reader}: invalid cached feature rows')
            post.append(after[indices])
            pre.append(before[indices])
        part = meta.iloc[indices][['event_id', 'subject', *KEY]].copy()
        part['word_index'] = part.word_index.map(int)
        part['truth'] = events.truth.to_numpy()
        parts.append(part)
    meta = pd.concat(parts, ignore_index=True).merge(labels[[*KEY, 'polarity', 'aspect']], on=KEY,
                                                   how='left', validate='many_to_one', sort=False)
    if (meta.aspect.isna().any() or not meta.truth.eq(meta.polarity).all()
            or len(meta[KEY].drop_duplicates()) != expected_occurrences
            or meta.event_id.tolist() != [event for part in parts for event in part.event_id]):
        raise ValueError(f'{dataset}: annotation coverage, polarity or row alignment differs')
    keep = meta.aspect.ne('OTHER_UNCLEAR').to_numpy()
    features = {'Post-onset EEG': np.concatenate(post)[keep], 'Pre-onset EEG': np.concatenate(pre)[keep]}
    if any(not np.isfinite(matrix).all() for matrix in features.values()):
        raise ValueError(f'{dataset}: nonfinite values in the selected EEG cache')
    identity = dict(dataset=dataset, task=task, frozen_trials=len(meta), eligible_trials=int(keep.sum()),
                    frozen_roster_sha256=roster_sha, aspect_labels_sha256=label_digest, cached_files=cache_hashes,
                    excluded_unclear=meta.loc[~keep, 'truth'].value_counts().to_dict())
    return meta.loc[keep].reset_index(drop=True), features, identity


def matched_groups(meta, indices, size, rng):
    """Shuffle within aspect for selection, then remove aspect constraints for the control."""
    semantic, random = [], []
    partition = meta.iloc[indices]
    for _, reader_class in partition.groupby(['subject', 'truth'], sort=True):
        groups = []
        for _, aspect in reader_class.groupby('aspect', sort=True):
            shuffled = rng.permutation(aspect.index.to_numpy())
            groups.extend(shuffled[start:start+size] for start in range(0, len(shuffled)-size+1, size))
        if not groups:
            continue
        same_trials = np.concatenate(groups)
        shuffled = rng.permutation(same_trials)
        semantic.extend(groups)
        random.extend(shuffled[start:start+size] for start in range(0, len(shuffled), size))
    semantic = np.asarray(semantic, dtype=int).reshape(-1, size)
    random = np.asarray(random, dtype=int).reshape(-1, size)
    selected = semantic.ravel()
    if (len(np.unique(selected)) != len(selected) or not np.isin(selected, indices).all()
            or not np.array_equal(np.sort(selected), np.sort(random.ravel()))):
        raise ValueError('Averaging arms differ in their retained events')
    return {'Meaning grouped': semantic, 'Random same class': random}


def run_dataset(dataset, meta, features):
    y = meta.truth.to_numpy()
    readers = meta.subject.to_numpy()
    aspects = meta.aspect.to_numpy()
    event_ids = meta.event_id.to_numpy()
    folds, spec = archive.grouped_splits(y, readers, max_folds=3)
    if len(folds) != 3:
        raise ValueError(f'{dataset}: expected three valid held-out-reader folds')
    scores, support = [], []
    for size in SIZES:
        for repeat, seed in enumerate(SEEDS[:1] if size == 1 else SEEDS, 1):
            partitions, supported = [], True
            for fold, (train, test) in enumerate(folds, 1):
                rng = np.random.default_rng(np.random.SeedSequence([seed, size, fold]))
                if size == 1:
                    train_groups, test_groups = {'Individual': train[:, None]}, {'Individual': test[:, None]}
                else:
                    train_groups = matched_groups(meta, train, size, rng)
                    test_groups = matched_groups(meta, test, size, rng)
                partitions.append((train_groups, test_groups))
                for side, eligible, groups in [('train', train, train_groups), ('test', test, test_groups)]:
                    reference = next(iter(groups.values()))
                    by_class = Counter(y[reference[:, 0]])
                    if min(by_class.get(c, 0) for c in CLASSES) < 2:
                        supported = False
                    for arm, membership in groups.items():
                        if not (np.all(y[membership] == y[membership[:, :1]])
                                and np.all(readers[membership] == readers[membership[:, :1]])):
                            raise ValueError('An average mixed readers or sentiments')
                        pure = np.all(aspects[membership] == aspects[membership[:, :1]], axis=1)
                        if arm == 'Meaning grouped' and not pure.all():
                            raise ValueError('Meaning-based average mixed aspects')
                        event_groups = event_ids[membership].tolist()
                        support.append(dict(dataset=dataset, size=size, repeat=repeat, seed=seed,
                                            fold=fold, partition=side, arm=arm,
                                            negative=by_class['negative'], positive=by_class['positive'],
                                            eligible_trials=len(eligible), retained_trials=int(membership.size),
                                            same_aspect_groups=int(pure.sum()),
                                            group_assignment_sha256=archive.digest(event_groups)))
            if not supported:
                print(f'{dataset}: size {size}, regrouping {repeat} unavailable (fewer than two averages per class in a fold partition)', flush=True)
                scores.append(dict(dataset=dataset, size=size, repeat=repeat, seed=seed, status='unavailable'))
                continue
            for arm in partitions[0][0]:
                for input_name, matrix in features.items():
                    predictions, truths = [], []
                    for train, test in partitions:
                        tr, te = train[arm], test[arm]
                        model = archive.model_for('logistic', 2)
                        model.fit(matrix[tr].mean(axis=1), y[tr[:, 0]])
                        predictions.extend(model.predict(matrix[te].mean(axis=1)))
                        truths.extend(y[te[:, 0]])
                    scores.append(dict(dataset=dataset, size=size, repeat=repeat, seed=seed, status='completed',
                                       arm=arm, input=input_name, evaluated_samples=len(truths),
                                       evaluated_trials=len(truths)*size, **archive.metrics(truths, predictions, CLASSES)))
            print(f'{dataset}: finished size {size}, regrouping {repeat}', flush=True)
    fold_records = [dict(fold=i, train_readers=sorted(set(readers[tr])), test_readers=sorted(set(readers[te])))
                    for i, (tr, te) in enumerate(folds, 1)]
    return scores, support, dict(**spec, reader_groups=fold_records)


def differences(scores):
    records = []
    keys = ['dataset', 'input', 'size', 'repeat', 'seed']
    complete = scores.loc[scores.status.eq('completed') & scores['size'].gt(1)]
    for key, arms in complete.groupby(keys, sort=True):
        semantic, random = (arms.set_index('arm').loc[arm] for arm in ('Meaning grouped', 'Random same class'))
        if semantic.evaluated_samples != random.evaluated_samples:
            raise ValueError('Evaluated sample counts differ between paired arms')
        records.append(dict(zip(keys, key), evaluated_samples=int(semantic.evaluated_samples),
                            evaluated_trials=int(semantic.evaluated_trials),
                            meaning_ba=semantic.balanced_accuracy, random_ba=random.balanced_accuracy,
                            ba_difference=semantic.balanced_accuracy-random.balanced_accuracy,
                            meaning_f1=semantic.macro_f1, random_f1=random.macro_f1,
                            f1_difference=semantic.macro_f1-random.macro_f1))
    return pd.DataFrame(records, columns=keys+['evaluated_samples','evaluated_trials','meaning_ba','random_ba',
                                              'ba_difference','meaning_f1','random_f1','f1_difference'])


def write_csv(store, filename, frame):
    stream = io.StringIO(newline='')
    frame.to_csv(stream, index=False, lineterminator='\n')
    store.bytes(filename, stream.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thesis-root', required=True, type=Path)
    parser.add_argument('--aspects', required=True, type=Path)
    args = parser.parse_args()
    results = args.thesis_root / 'Results/word_sentiment_eeg'
    scores, support, inputs = [], [], []
    for dataset in DATASETS:
        meta, features, identity = load_trials(results, args.aspects, dataset)
        rows, coverage, spec = run_dataset(dataset, meta, features)
        scores.extend(rows)
        support.extend(coverage)
        inputs.append(dict(**identity, split=spec))
    scores = pd.DataFrame(scores)
    paired = differences(scores)
    summary = paired.groupby(['dataset', 'input', 'size'], as_index=False).agg(
        regroupings=('repeat','count'), evaluated_samples=('evaluated_samples','first'),
        evaluated_trials=('evaluated_trials','first'),
        meaning_ba=('meaning_ba','mean'), random_ba=('random_ba','mean'), ba_difference=('ba_difference','mean'),
        ba_difference_min=('ba_difference','min'), ba_difference_max=('ba_difference','max'),
        meaning_f1=('meaning_f1','mean'), random_f1=('random_f1','mean'), f1_difference=('f1_difference','mean'))
    store = ImmutableStore(results / 'semantic_sentiment_averaging', OUTPUT_BUDGET)
    store.json('inputs.json', dict(datasets=inputs, sizes=SIZES, seeds=SEEDS))
    for name, frame in [('scores',scores), ('paired_differences',paired), ('summary',summary),
                        ('fold_support',pd.DataFrame(support))]:
        write_csv(store, f'{name}.csv', frame)
    files = ['inputs.json','scores.csv','paired_differences.csv','summary.csv','fold_support.csv']
    store.json('complete.json', dict(status='completed',
               checksums={name:archive.file_digest(store.root/name) for name in files}))
    print(f'COMPLETE: {store.root}', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
