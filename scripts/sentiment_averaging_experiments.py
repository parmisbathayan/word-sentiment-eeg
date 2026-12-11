"""Resumable TeCo–ZuCo sentiment averaging experiments on Colab CPU."""
import argparse
import json
import shutil
import fcntl
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import classify_all_reading_tasks as prior
import linguistic_targets as ling
import teco_other_targets as models
from sentiment_averaging_inputs import Study, load_inputs, with_refixations
from sentiment_averaging_report import report
from word_sentiment_eeg.common import atomic_npz, digest, file_digest, write_json

OUT = 'sentiment_averaging_experiments_v1'
K = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 'max40']
K_TRANSFER = [*K, 50, 60, 'all']
SPLITS = ('reader', 'sentence', 'word', 'familiar')
TARGETS = list(prior.SENTIMENT)
POLARITY = TARGETS[0]
SEEDS = range(10)
DRAWS = 30
PERMUTATIONS = 100
REGROUPINGS = 200
MODELS = ('fixed_eeg', 'pre_onset', 'dummy')
SETTINGS = {
    'pooled': {}, 'pooled_equal_train': {}, 'extra_to_task1': {}, 'task1_to_extra': {},
    'all_fixations': {}, 'contextual_wider': {}, 'source_sentence': {},
    'regional_means': {'input': 'regional_means'}, 'lr_c0.1': {'C': .1}, 'lr_c0.01': {'C': .01},
    'pca10': {'pca': True}, 'window_224_304': {'input': 'window_224_304'},
    'window_280_360': {'input': 'window_280_360'}, 'window_300_500': {'input': 'regional_300_500'},
    'central': {'input': 'region_central'}, 'whole_head': {'input': 'window_224_304_whole_head'},
    'central_224_304': {'input': 'window_224_304_central'},
    'mixed_reader': {'groups': 'mixed_reader'}, 'same_occurrence': {'groups': 'same_occurrence'},
    'keep_leftovers': {'groups': 'keep_leftovers'}, 'balanced_agreement': {'balance': True},
    'residualized': {'residualize': True},
}
TRANSFERABLE = set(SETTINGS) - {'pooled', 'pooled_equal_train', 'extra_to_task1', 'task1_to_extra', 'all_fixations'}


def salt(*parts):
    return int(digest(parts)[:8], 16)


def group_list(meta, y, indices, size, seed, policy=None):
    if size == 1 or (policy is None and size != 'all'):
        try:
            return prior.acquisition_groups(meta, y, indices, size, seed)
        except ValueError:
            return []
    cols = {'mixed_reader': ['task'], 'same_occurrence': ['task', 'sentence_key', 'word_index']}
    table = meta.iloc[indices].assign(label=y[indices])
    keys = [*cols.get(policy, ['subject', 'task']), 'label']
    cap = None if size == 'all' else int(str(size).removeprefix('max'))
    rng = np.random.default_rng(seed)
    groups = []
    for _, subset in table.groupby(keys, sort=True):
        order = rng.permutation(subset.index.to_numpy())
        limit = cap or len(order)
        for start in range(0, len(order), limit):
            group = order[start:start + limit]
            if len(group) == limit or policy == 'keep_leftovers' or str(size).startswith('max'):
                groups.append(group)
    return groups


def rows_for_draw(study, teco, spec, target):
    if spec['draw'] < 0:
        return study
    words = ['sentence_key', 'word_index']
    rng = np.random.default_rng(salt('draw', spec['variant'], spec['draw'], target))
    left, right = study.meta, teco.meta
    if spec['variant'] == 'word_matched':
        sources = [part.assign(y=y) for part, y in ((left, study.y), (right, teco.y))]
        if any((part.groupby(words).y.nunique() > 1).any() for part in sources):
            raise ValueError('Conflicting labels for the same source word occurrence')
        have, matched = [part.drop_duplicates(words) for part in sources]
        want = matched.y.value_counts()
        picked = []
        for label, n in want.items():
            available = have.loc[have.y == label, words]
            if len(available) < n:
                raise ValueError(f'Only {len(available)} ZuCo occurrences for {study.classes[label]}; need {n}')
            picked.append(available.iloc[rng.choice(len(available), n, replace=False)])
        keys = pd.MultiIndex.from_frame(pd.concat(picked))
        return study.take(np.flatnonzero(pd.MultiIndex.from_frame(left[words]).isin(keys)))
    a = left.groupby('subject').size().sort_values(kind='stable').index
    b = right.groupby('subject').size().sort_values(kind='stable').index
    if len(a) != len(b):
        raise ValueError('Exact reader-count matching requires equal reader counts')
    picked = []
    for z, t in zip(a, b):
        for label, name in enumerate(study.classes):
            available = np.flatnonzero(left.subject.eq(z).to_numpy() & (study.y == label))
            n = int((right.subject.eq(t).to_numpy() & (teco.y == label)).sum())
            if n > len(available):
                raise ValueError(f'Count-matched reader {z} has {len(available)} {name} trials; needs {n}')
            picked.extend(rng.choice(available, n, replace=False))
    return study.take(np.sort(picked))


def strip_unfamiliar(meta, train, test):
    for column in ('subject', 'sentence_key', 'word_identity'):
        test = test[meta[column].iloc[test].isin(meta[column].iloc[train]).to_numpy()]
    return test


def split_for(study, mode, seed):
    meta, y = study.meta, study.y
    index = np.arange(len(y))
    if 'parent_event' not in meta:
        return ling.safe_splits(meta, y, index, mode, 3, seed)
    base = np.flatnonzero(meta.event_id.eq(meta.parent_event))
    splits = ling.safe_splits(meta, y, base, mode, 3, seed)
    shifted = meta.assign(sentence_position=meta.task.astype(str) + '/' + meta.sentence_position.astype(str))
    result = []
    for train, test, _ in splits:
        train = index[meta.parent_event.isin(meta.event_id.iloc[train])]
        test = index[meta.parent_event.isin(meta.event_id.iloc[test])]
        clean, _ = prior.cache.old.archive.purge_overlapping_train(shifted, y, [(train, test)])
        kept = clean[0][0]
        if set(meta.parent_event.iloc[kept]) & set(meta.parent_event.iloc[test]):
            raise AssertionError('A source fixation occurrence crossed the partition')
        result.append((kept, strip_unfamiliar(meta, kept, test) if mode == 'familiar' else test, {}))
    return result


def route_split(meta, y, train, test, variant, mode, seed, nclass):
    if variant in {'extra_to_task1', 'task1_to_extra'}:
        base = meta.task.eq('task1').to_numpy()
        from_task1 = variant == 'task1_to_extra'
        train, test = train[base[train] == from_task1], test[base[test] != from_task1]
    if variant in {'pooled_equal_train', 'balanced_agreement'}:
        rng = np.random.default_rng(seed)
        counts = np.bincount(y[train], minlength=nclass)
        if variant == 'pooled_equal_train':
            base = meta.task.iloc[train].eq('task1').to_numpy()
            counts = np.bincount(y[train[base]], minlength=nclass)
        else:
            counts[:] = counts.min()
        train = np.sort(np.concatenate([rng.choice(train[y[train] == c], n, replace=False)
                                        for c, n in enumerate(counts)]))
        if variant == 'balanced_agreement':
            count = np.bincount(y[test], minlength=nclass).min()
            test = np.sort(np.concatenate([rng.choice(test[y[test] == c], count, replace=False)
                                           for c in range(nclass)]))
    if mode == 'familiar':
        test = strip_unfamiliar(meta, train, test)
    return train, test


def group_labels(groups, y):
    return y[np.fromiter((g[0] for g in groups), dtype=int)]


def lacks(groups, y, classes, partition, minimum):
    labels = group_labels(groups, y)
    counts = np.bincount(labels, minlength=len(classes))
    sparse = [f'{label} ({counts[j]}/{minimum})' for j, label in enumerate(classes) if counts[j] < minimum]
    return f'Too few {partition} averages: ' + ', '.join(sparse) if sparse else ''


def scores(matrix):
    support = matrix.sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = matrix.diagonal(axis1=-2, axis2=-1) / support
        f1 = np.divide(2 * matrix.diagonal(axis1=-2, axis2=-1), support + matrix.sum(axis=-2),
                       out=np.zeros(recall.shape), where=(support + matrix.sum(axis=-2)) > 0)
    return recall.mean(axis=-1), f1.mean(axis=-1)


class MissingWordProperties(ValueError):
    pass


def fit_word_residuals(nuisance, groups, train_x):
    train_w = ling.fast_means(nuisance, groups)
    if not np.isfinite(train_w).any(axis=0).all():
        raise MissingWordProperties('No training values for at least one word property')
    medians = np.nanmedian(train_w, axis=0)
    train_w = np.where(np.isfinite(train_w), train_w, medians)
    beta = np.linalg.lstsq(train_w, train_x, rcond=None)[0]
    return train_x - train_w @ beta, (nuisance, medians, beta)


def fit_model(x, groups, y, option, seed, *, pre=False, task=False, dummy=False, nuisance=None):
    truth = group_labels(groups, y)
    if len(groups) > ling.CAP:
        index = np.arange(len(groups))
        if np.unique(truth, return_counts=True)[1].min() >= 2:
            ix, _ = train_test_split(index, train_size=ling.CAP, stratify=truth, random_state=seed)
        else:
            rng = np.random.default_rng(seed)
            reserved = [rng.choice(index[truth == item]) for item in np.unique(truth)]
            extra = rng.choice(np.setdiff1d(index, reserved), ling.CAP - len(reserved), replace=False)
            ix = np.sort(np.r_[reserved, extra])
        groups, truth = [groups[i] for i in ix], truth[ix]
    train_x = ling.fast_means(x, groups)
    correction = None
    if nuisance is not None and option.get('residualize') and not (pre or task or dummy):
        train_x, correction = fit_word_residuals(nuisance, groups, train_x)
    algorithm = 'dummy' if dummy else f'lr_{option.get("C", 1) if not (pre or task) else 1}'
    estimator = models.estimator(algorithm, len(np.unique(truth)))
    if option.get('pca') and not (pre or task or dummy):
        n = min(10, train_x.shape[1], len(train_x) - 1)
        estimator.steps.insert(-1, ('pca', PCA(n_components=n, svd_solver='full', random_state=seed)))
    estimator.fit(train_x, truth)
    return estimator, correction, len(groups)


def model_inputs(study, option, pooled):
    available = {'fixed_eeg': study.x[option.get('input', 'regional_bins')],
                 'pre_onset': study.x['pre_control'], 'dummy': study.x['regional_bins']}
    if pooled:
        available['task_only'] = pd.get_dummies(study.meta.task).to_numpy(dtype=np.float32)
    return available


def decision(estimator, values):
    if hasattr(estimator, 'decision_function'):
        raw = estimator.decision_function(values)
        return np.c_[-raw, raw] if raw.ndim == 1 else raw
    return estimator.predict_proba(values)


def confusions(meta, groups, truth, pred, nclass, breakdowns):
    flat = truth * nclass + pred
    result = {'all': np.bincount(flat, minlength=nclass**2).reshape(nclass, nclass)}
    if breakdowns:
        first = np.fromiter((g[0] for g in groups), dtype=int)
        for col, prefix in breakdowns:
            values = meta[col].to_numpy()[first]
            for item in np.unique(values):
                result[f'{prefix}:{item}'] = np.bincount(flat[values == item], minlength=nclass**2).reshape(nclass, nclass)
    return result


def add_results(totals, key, values, nfit):
    for name, matrix in values.items():
        entry = totals.setdefault((*key, name), [np.zeros(matrix.shape, dtype=np.int64), 0, 0])
        entry[0] += matrix
        entry[1] += nfit
        entry[2] += 1


def balanced_groups(groups, y, nclass, rng):
    labels = group_labels(groups, y)
    n = np.bincount(labels, minlength=nclass).min()
    selected = [rng.choice(np.flatnonzero(labels == c), n, replace=False) for c in range(nclass)]
    return [groups[i] for i in np.sort(np.concatenate(selected))]


def regular(study, train, test, spec, seed, fold, totals, errors):
    meta, y, classes = study.meta, study.y, study.classes
    option = SETTINGS.get(spec['variant'], {})
    inputs = model_inputs(study, option, spec['scope'] == 'pooled')
    if spec['experiment'] == 'E4':
        inputs = {'fixed_eeg': inputs['fixed_eeg']}
    breakdowns = [('task', 'task')] if spec['scope'] == 'pooled' else []
    for size in K:
        key = (str(size), 'matched', 0)
        tr = group_list(meta, y, train, size, salt(seed, fold, 'train', size), option.get('groups'))
        te = group_list(meta, y, test, size, salt(seed, fold, 'test', size), option.get('groups'))
        reason = lacks(tr, y, classes, 'training', 1) or lacks(te, y, classes, 'test', 2)
        if reason:
            for name in inputs:
                errors.setdefault((*key, name), []).append(f'Fold {fold + 1}: {reason}')
            continue
        if option.get('balance'):
            rng = np.random.default_rng(salt(seed, fold, 'balance', size))
            tr, te = [balanced_groups(groups, y, len(classes), rng) for groups in (tr, te)]
        for name, x in inputs.items():
            try:
                estimator, correction, nfit = fit_model(x, tr, y, option, seed, pre=name == 'pre_onset',
                                                        dummy=name == 'dummy', task=name == 'task_only',
                                                        nuisance=study.nuisance)
            except MissingWordProperties as error:
                errors.setdefault((*key, name), []).append(f'Fold {fold + 1}: {error}')
                continue
            vector = ling.fast_means(x, te)
            if correction is not None:
                nuisance, medians, beta = correction
                test_w = ling.fast_means(nuisance, te)
                vector -= np.where(np.isfinite(test_w), test_w, medians) @ beta
            truth = group_labels(te, y)
            predicted = estimator.predict(vector).astype(int)
            add_results(totals, (*key, name), confusions(meta, te, truth, predicted, len(classes), breakdowns), nfit)


def transfer(study, train, test, spec, seed, fold, totals, errors, out):
    meta, y, classes = study.meta, study.y, study.classes
    test = np.asarray(test)
    train_sizes = [1] if spec['experiment'] == 'E5' else [1, 5]
    inputs = model_inputs(study, {}, False)
    for k_train in train_sizes:
        tr = group_list(meta, y, train, k_train, salt(seed, fold, 'train', k_train))
        reason = lacks(tr, y, classes, 'training', 1)
        if reason:
            for size in K_TRANSFER:
                for name in inputs:
                    errors.setdefault((str(size), str(k_train), name), []).append(f'Fold {fold + 1}: {reason}')
            continue
        path = out / 'decisions' / job_key({**spec, 'experiment': 'E2'}) / f'seed{seed}_fold{fold}_train{k_train}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved['event_id'], meta.event_id.iloc[test].to_numpy(str)):
                    raise ValueError(f'Cached decision events differ: {path}')
                raw = saved['scores']
                nfit = int(saved['nfit'])
        else:
            decisions = []
            for name, x in inputs.items():
                clf, _, nfit = fit_model(x, tr, y, {}, seed, pre=name == 'pre_onset', dummy=name == 'dummy')
                decisions.append(decision(clf, x[test]))
            raw = np.stack(decisions, axis=1)
            atomic_npz(path, scores=raw.astype(np.float32), nfit=np.asarray(nfit),
                       event_id=meta.event_id.iloc[test].to_numpy(str))
            raw = raw.astype(np.float32)
        # Vectorized random orders, shared across K and all models. Each prefix
        # interval gives the mean decision for one disjoint true-class group.
        local = meta.iloc[test].reset_index(drop=True).assign(label=y[test])
        chunks = list(local.groupby(['subject', 'task', 'label'], sort=True).indices.items())
        rng = np.random.default_rng(salt(seed, fold, 'regroup'))
        reps = REGROUPINGS
        for start in range(0, reps, 32):
            batch = min(32, reps - start)
            matrices = {}
            for (reader, _, truth), ix in chunks:
                order = rng.random((batch, len(ix))).argsort(axis=1)
                shuffled = raw[ix[order]]
                prefix = np.concatenate([np.zeros_like(shuffled[:, :1]), np.cumsum(shuffled, axis=1, dtype=np.float64)], axis=1)
                for size in K_TRANSFER:
                    cap = len(ix) if size == 'all' else int(str(size).removeprefix('max'))
                    end = len(ix) if size in ('all', 'max40') else (len(ix) // cap) * cap
                    if not end:
                        continue
                    a = np.arange(0, end, cap)
                    b = np.minimum(a + cap, end)
                    pred = (prefix[:, b] - prefix[:, a]).argmax(axis=-1)
                    counts = (pred[..., None] == np.arange(len(classes))).sum(axis=1)
                    for part in (('all', f'reader:{reader}') if spec['experiment'] == 'E5' else ('all',)):
                        matrix = matrices.setdefault((size, part), np.zeros(
                            (batch, len(inputs), len(classes), len(classes)), dtype=np.int64))
                        matrix[:, :, truth, :] += counts
            for size in K_TRANSFER:
                values = matrices.get((size, 'all'))
                if values is None or values[0, 0].sum(axis=1).min() < 2:
                    test_counts = values[0, 0].sum(axis=1) if values is not None else np.zeros(len(classes), int)
                    text = ', '.join(f'{label} ({n}/2)' for label, n in zip(classes, test_counts) if n < 2)
                    for name in inputs:
                        errs = errors.setdefault((str(size), str(k_train), name), [])
                        reason = f'Fold {fold + 1}: Too few test averages: {text}'
                        if reason not in errs:
                            errs.append(reason)
                    continue
                for (k, partition), values in matrices.items():
                    if k != size:
                        continue
                    for mi, name in enumerate(inputs):
                        for r in range(batch):
                            add_results(totals, (str(size), str(k_train), start + r, name),
                                        {partition: values[r, mi]}, nfit)


def job_key(spec):
    return '/'.join(str(spec[k]) for k in ('experiment', 'variant', 'dataset', 'scope', 'target', 'split', 'draw'))


def output_rows(spec, seed, totals, errors, invalid=''):
    sizes = K_TRANSFER if spec['experiment'] in ('E2', 'E5') else K
    tr_sizes = ['1', '5'] if spec['experiment'] == 'E2' else ['1'] if spec['experiment'] == 'E5' else ['matched']
    names = ['fixed_eeg'] if spec['experiment'] == 'E4' else [*MODELS]
    if spec['scope'] == 'pooled':
        names.append('task_only')
    by_condition = {}
    for (size, train_size, _, model, evaluation), value in totals.items():
        by_condition.setdefault((size, train_size, model), {}).setdefault(evaluation, []).append(value)
    rows = []
    for size in map(str, sizes):
        for train_size in tr_sizes:
            for name in names:
                prefix = (size, train_size)
                computed = by_condition.get((*prefix, name), {})
                common = dict(**spec, K=size, train_K=train_size, seed=seed, model=name)
                if not computed:
                    rows.append(dict(**common, evaluation='all', status='unavailable',
                                     reason=invalid or ' | '.join(errors.get((*prefix, name), [])) or 'No eligible averages'))
                    continue
                for evaluation, entries in sorted(computed.items()):
                    matrix = np.stack([e[0] for e in entries])
                    valid = matrix.sum(axis=-1).min(axis=-1) >= (1 if evaluation.startswith('reader:') else 2)
                    if not valid.any():
                        rows.append(dict(**common, evaluation=evaluation, status='unavailable', reason='Missing evaluation classes'))
                        continue
                    selected = matrix[valid]
                    ba, f1 = scores(selected)
                    reason = ' | '.join(errors.get((*prefix, name), []))
                    folds = max(e[2] for e in entries)
                    rows.append(dict(**common, evaluation=evaluation, status='completed' if folds == 3 else 'partial',
                                     reason=reason, BA=ba.mean(), macro_F1=f1.mean(),
                                     n_averages=selected.sum(axis=(1, 2)).mean(),
                                     n_train_vectors=np.mean([e[1] for e in entries]), folds=folds,
                                     regroupings=int(valid.sum()), regroup_BA_min=ba.min(), regroup_BA_max=ba.max()))
    return rows


def run_seed(study, spec, iteration, seed, out):
    totals, errors = {}, {}
    try:
        splits = split_for(study, spec['split'], seed)
    except ValueError as e:
        return output_rows(spec, iteration, totals, errors, str(e))
    if spec['experiment'] == 'E4':
        rng = np.random.default_rng(salt('shuffle', iteration, spec['variant']))
        y = study.y.copy()
        for indices in study.meta.groupby('subject').indices.values():
            y[indices] = rng.permutation(y[indices])
        study = Study(study.meta, y, study.classes, study.x, study.nuisance)
    for fold, (train, test, _) in enumerate(splits):
        train, test = route_split(study.meta, study.y, train, test, spec['variant'], spec['split'],
                                  salt(seed, fold, 'route'), len(study.classes))
        if spec['experiment'] in ('E2', 'E5'):
            if len(test):
                transfer(study, train, test, spec, seed, fold, totals, errors, out)
        else:
            regular(study, train, test, spec, seed, fold, totals, errors)
    return output_rows(spec, iteration, totals, errors)


def specs(experiment, targets, selected, confirm_zuco=False):
    for target in targets:
        for split in SPLITS:
            def make(variant, dataset, scope, draw=-1):
                return dict(experiment=experiment, variant=variant, dataset=dataset,
                            scope=scope, target=target, split=split, draw=draw)
            if experiment in ('E1', 'E2', 'E5'):
                yield make('task1_baseline', 'teco', 'task1')
                yield make('full_zuco', 'zuco', 'SR')
                if experiment != 'E5':
                    for variant in ('trial_matched', 'word_matched'):
                        yield from (make(variant, 'zuco', 'SR', draw) for draw in range(DRAWS))
            elif experiment == 'E3':
                if confirm_zuco:
                    for variant in selected.get(target, []):
                        yield make(variant, 'zuco', 'SR')
                else:
                    for variant in SETTINGS:
                        scope = 'pooled' if variant in {'pooled', 'pooled_equal_train', 'extra_to_task1', 'task1_to_extra'} else 'task1'
                        yield make(variant, 'teco', scope)
            elif target == POLARITY:
                yield make('task1_baseline', 'teco', 'task1')
                yield make('trial_matched', 'zuco', 'SR', 0)


def print_progress(spec, done):
    print(f'{job_key(spec)}: {done}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--thesis-root', type=Path, required=True)
    p.add_argument('--experiment', choices=['prepare', 'windows', 'report', 'E1', 'E2', 'E3', 'E4', 'E5'], required=True)
    p.add_argument('--minutes', type=float, default=25)
    p.add_argument('--target', choices=TARGETS)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--max-jobs', type=int)
    p.add_argument('--zuco-followup', action='store_true')
    a = p.parse_args()
    if not 0 <= a.shard < a.shards or a.minutes <= 0:
        p.error('Require 0 <= shard < shards and positive minutes')
    out = a.thesis_root / prior.RESULTS / OUT
    out.mkdir(parents=True, exist_ok=True)
    readme = Path(__file__).resolve().parents[1] / 'docs/Sentiment_Averaging_README.md'
    if not (out / 'README.md').is_file():
        shutil.copyfile(readme, out / 'README.md')
    if a.experiment == 'report':
        report(out)
        return
    if a.experiment in ('prepare', 'windows'):
        meta, data = load_inputs(a.thesis_root, out, initialize=a.experiment == 'prepare',
                                 exact_windows=a.experiment == 'windows')
        print(meta.groupby(['dataset', 'task'])[TARGETS].count().to_string(), flush=True)
        return
    with (out / f'.{a.experiment}_{a.shard}_{a.shards}_{a.zuco_followup}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        advance(a, out)


def advance(args, out):
    deadline = time.monotonic() + args.minutes * 60
    meta, data = load_inputs(args.thesis_root, out)
    if args.zuco_followup and args.experiment != 'E3':
        raise ValueError('--zuco-followup applies only to E3')
    from sentiment_averaging_report import promising
    selected = promising(out, TRANSFERABLE) if args.zuco_followup else {}
    if args.zuco_followup and not selected:
        print('No completed TeCo settings meet the ZuCo follow-up threshold yet.', flush=True)
    protocol = dict(version=1, seed_count=len(SEEDS), permutations=PERMUTATIONS, regroupings=REGROUPINGS,
                    draws=DRAWS, source=file_digest(out / 'inputs/complete.json'),
                    code={p.name: file_digest(p) for p in [Path(__file__), Path(__file__).with_name(
                        'sentiment_averaging_inputs.py'), Path(ling.__file__), Path(models.__file__), Path(prior.__file__)]})
    marker = out / 'protocol.json'
    if marker.is_file():
        if json.loads(marker.read_text()) != protocol:
            raise ValueError('Existing fits use a different input or code revision')
    else:
        write_json(marker, protocol)
    targets = [args.target] if args.target else TARGETS if args.experiment in ('E1', 'E2', 'E3') else [POLARITY]
    sources = {}
    finished = 0
    for i, spec in enumerate(specs(args.experiment, targets, selected, args.zuco_followup)):
        if i % args.shards != args.shard:
            continue
        if args.max_jobs is not None and finished >= args.max_jobs:
            break
        if time.monotonic() >= deadline:
            print('Time budget reached. Rerun this cell to continue from the saved seed checkpoints.', flush=True)
            return
        root = out / 'fits' / job_key(spec)
        number = len(SEEDS) if spec['experiment'] != 'E4' else PERMUTATIONS
        iterations = range(number)
        previous = root / 'missing_input.json'
        if not previous.is_file() and all((root / f'seed{s}.csv').is_file() for s in iterations):
            continue
        variant, dataset, scope, target = (spec[k] for k in ('variant', 'dataset', 'scope', 'target'))
        try:
            key = (dataset, scope, target, variant if variant in {'contextual_wider', 'source_sentence', 'all_fixations'} else '')
            if key not in sources:
                study = Study.from_cache(meta, data, *key)
                if key[-1] == 'all_fixations':
                    study = with_refixations(study, args.thesis_root, out, meta)
                sources[key] = study
            study = sources[key]
            if spec['draw'] >= 0:
                teco = Study.from_cache(meta, data, 'teco', 'task1', target, '')
                study = rows_for_draw(study, teco, spec, target)
            study.require(SETTINGS.get(variant, {}).get('input', 'regional_bins'))
            reason = ''
        except (ValueError, FileNotFoundError) as error:
            reason = str(error)
        if previous.is_file() and not reason:
            # A new archive input can make an earlier unavailable result runnable.
            for path in root.glob('seed*.csv'):
                path.rename(path.with_suffix('.missing.csv.bak'))
            previous.unlink()
        elif reason and not previous.is_file():
            write_json(previous, {'reason': reason})
        elif previous.is_file() and all((root / f'seed{s}.csv').is_file() for s in iterations):
            continue
        for s in iterations:
            path = root / f'seed{s}.csv'
            if path.is_file():
                continue
            if time.monotonic() >= deadline:
                print('Time budget reached. Rerun this cell to continue from the saved seed checkpoints.', flush=True)
                return
            seed = salt('outer', spec['split'], s % len(SEEDS))
            if s == 0 or s % 5 == 0:
                print_progress(spec, f'seed {s + 1}/{number}')
            rows = output_rows(spec, s, {}, {}, reason) if reason else run_seed(study, spec, s, seed, out / 'fits')
            for row in rows:
                row['split_seed'] = seed
                row['chance_BA'] = 1 / len(prior.SENTIMENT[target])
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.tmp')
            pd.DataFrame(rows).to_csv(temp, index=False)
            temp.replace(path)
        print_progress(spec, f'{number} seeds saved' if not reason else reason)
        finished += 1
    print(f'{args.experiment}: selected shard finished or all existing checkpoints kept', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
