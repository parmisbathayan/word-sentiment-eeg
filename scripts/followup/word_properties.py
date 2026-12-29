"""Does the sentiment score survive without word length, word frequency and position?"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import common

NAME = 'word_properties'
LANGUAGES = ('teco', 'zuco')
TARGETS = ('neutral_nonneutral', 'sentiment_three_class', 'sentiment_binary')
SPLITS = ('reader', 'sentence', 'word', 'familiar')
# Words are matched on exact length, exact count in the dataset and quarter of the sentence.
POSITION_PARTS = 4
CONDITIONS = {'normal': ('eeg', 'pre', 'words'), 'removed': ('eeg', 'pre'),
              'balanced': ('eeg', 'pre', 'words'), 'cut': ('eeg', 'pre')}
KEYS = ['dataset', 'target', 'split', 'K', 'condition', 'input']
COLUMNS = KEYS + ['ba_mean', 'ba_sd', 'n_seeds', 'n_averages', 'n_train', 'status', 'reason']

# Unseen readers, mean of 10 seeds, from the averaging experiments.
OLD = [
    ('teco', 'neutral_nonneutral', 'normal', 'eeg', {'1': 52.27, '40': 61.70, 'max40': 63.71}),
    ('teco', 'neutral_nonneutral', 'normal', 'pre', {'1': 50.59, '40': 52.36, 'max40': 51.27}),
    ('teco', 'neutral_nonneutral', 'removed', 'eeg', {'1': 51.12, '40': 52.97, 'max40': 57.15}),
    ('teco', 'sentiment_three_class', 'normal', 'eeg', {'1': 34.69, '40': 38.06, 'max40': 41.40}),
    ('teco', 'sentiment_three_class', 'removed', 'eeg', {'1': 33.70, '40': 32.52, 'max40': 39.88}),
    ('zuco', 'neutral_nonneutral', 'normal', 'eeg', {'1': 51.16, '40': 53.75, 'max40': 54.34}),
    ('zuco', 'neutral_nonneutral', 'normal', 'pre', {'1': 49.60, '40': 47.41, 'max40': 47.12}),
    ('zuco', 'sentiment_three_class', 'normal', 'eeg', {'1': 34.32, '40': 37.74, 'max40': 38.36}),
]

# The same with C = 0.01, the best ZuCo setup so far.
OLD_STRONG = [
    ('teco', 'neutral_nonneutral', 'normal', 'eeg', {'1': 52.37, '40': 63.49, 'max40': 64.46}),
    ('zuco', 'neutral_nonneutral', 'normal', 'eeg', {'1': 51.38, '40': 56.26, 'max40': 55.81}),
]


def load_study(meta, data, dataset, target):
    from sentiment_averaging_inputs import Study
    full = common.study(meta, data, dataset, target)
    inputs = {'eeg': full.x['regional_bins'], 'pre': full.x['pre_control'], 'words': full.nuisance[:, 1:]}
    return Study(full.meta, full.y, full.classes, inputs, full.nuisance)


def word_cells(nuisance):
    """One number per kind of word, -1 when a property is missing."""
    length, frequency, position = nuisance[:, 1:].T
    known = np.isfinite(nuisance[:, 1:]).all(axis=1)
    part = np.minimum(np.floor(np.where(known, position, 0) * POSITION_PARTS), POSITION_PARTS - 1)
    table = np.column_stack([np.where(known, length, 0), np.where(known, np.expm1(frequency), 0).round(), part])
    cell = np.unique(table, axis=0, return_inverse=True)[1].ravel()
    return np.where(known, cell, -1)


def pick(table, keys, limit, rng):
    """Random rows, at most `limit` of them per key."""
    table = table.iloc[rng.permutation(len(table))]
    return np.sort(table.row[(table.groupby(keys).cumcount() < limit.loc[table.index]).to_numpy()].to_numpy())


def balance(study, cells, rows, rng):
    table = pd.DataFrame(dict(row=rows, reader=study.meta.subject.to_numpy()[rows], cell=cells[rows], y=study.y[rows]))
    table = table[table.cell >= 0].reset_index(drop=True)
    counts = table.groupby(['reader', 'cell', 'y']).size().unstack(fill_value=0)
    counts = counts.reindex(columns=range(len(study.classes)), fill_value=0).min(axis=1)
    limit = pd.Series(counts.reindex(pd.MultiIndex.from_frame(table[['reader', 'cell']])).to_numpy(), index=table.index)
    return pick(table, ['reader', 'cell', 'y'], limit, rng)


def cut(study, rows, like, rng):
    """Random trials, as many per reader and class as in `like`."""
    reader = study.meta.subject.to_numpy()
    table = pd.DataFrame(dict(row=rows, reader=reader[rows], y=study.y[rows]))
    wanted = pd.Series(1, index=pd.MultiIndex.from_arrays([reader[like], study.y[like]])).groupby(level=[0, 1]).sum()
    limit = pd.Series(wanted.reindex(pd.MultiIndex.from_frame(table[['reader', 'y']])).fillna(0).to_numpy(),
                      index=table.index)
    return pick(table, ['reader', 'y'], limit, rng)


def trial_sets(study, cells, split, train, test, seed, fold):
    """Training and test trials of each condition. Nothing is chosen across the two parts."""
    import sentiment_averaging_experiments as old

    def rng(name):
        return np.random.default_rng(old.salt(seed, fold, name))

    def seen(kept):
        # Fewer training trials can make a familiar word unfamiliar again.
        return old.strip_unfamiliar(study.meta, kept, test) if split == 'familiar' else test

    even_train = balance(study, cells, train, rng('balanced train'))
    even_test = balance(study, cells, seen(even_train), rng('balanced test'))
    cut_train = cut(study, train, even_train, rng('cut train'))
    cut_test = cut(study, seen(cut_train), even_test, rng('cut test'))
    return {'normal': (train, test), 'balanced': (even_train, even_test), 'cut': (cut_train, cut_test)}


def one_fit(study, name, train, test, seed, remove, C=1):
    """Same classifier as before. `remove` takes the word properties out with the training regression."""
    import linguistic_targets as ling
    import sentiment_averaging_experiments as old
    x, y = study.x[name], study.y
    model, correction, fitted = old.fit_model(x, train, y, {'residualize': remove, 'C': C}, seed, nuisance=study.nuisance)
    values = ling.fast_means(x, test)
    if correction is not None:
        nuisance, medians, beta = correction
        words = ling.fast_means(nuisance, test)
        values = values - np.where(np.isfinite(words), words, medians) @ beta
    n = len(study.classes)
    truth = old.group_labels(test, y)
    guess = model.predict(values).astype(int)
    return np.bincount(truth * n + guess, minlength=n * n).reshape(n, n), fitted


def class_summary(study, rows):
    frame = pd.DataFrame(study.nuisance[rows, 1:], columns=['length', 'logfreq', 'position'])
    frame['y'] = study.y[rows]
    result = []
    for code, label in enumerate(study.classes):
        part = frame[frame.y == code]
        result.append({'class': label, 'trials': len(part), **{f'{c}_mean': part[c].mean() if len(part) else np.nan
                                                               for c in ('length', 'logfreq', 'position')}})
    return result


def run_seed(study, split, number, sizes, path, C=1):
    import sentiment_averaging_experiments as old
    seed = old.salt('outer', split, number)
    totals, problems, tests = {}, {}, {}
    folds = []
    with threadpool_limits(limits=1):
        try:
            folds = old.split_for(study, split, seed)
        except ValueError as error:
            problems['all'] = str(error)
        cells = word_cells(study.nuisance)
        for fold, (train, test, _) in enumerate(folds):
            sets = trial_sets(study, cells, split, train, test, seed, fold)
            for condition, (tr, te) in sets.items():
                tests.setdefault(condition, []).append(te)
                also = ('removed',) if condition == 'normal' else ()
                for size in sizes:
                    a = old.group_list(study.meta, study.y, tr, size, old.salt(seed, fold, 'train', size))
                    b = old.group_list(study.meta, study.y, te, size, old.salt(seed, fold, 'test', size))
                    why = (old.lacks(a, study.y, study.classes, 'training', 1)
                           or old.lacks(b, study.y, study.classes, 'test', 2))
                    for kind in (condition, *also):
                        for name in CONDITIONS[kind]:
                            key = (str(size), kind, name)
                            if why:
                                problems.setdefault(key, why)
                                continue
                            try:
                                matrix, fitted = one_fit(study, name, a, b, seed, kind == 'removed', C)
                            except old.MissingWordProperties as error:
                                problems.setdefault(key, str(error))
                                continue
                            totals.setdefault(key, []).append((matrix, fitted))
    rows = []
    for size in map(str, sizes):
        for kind, names in CONDITIONS.items():
            for name in names:
                key = (size, kind, name)
                parts = totals.get(key, [])
                row = dict(K=size, condition=kind, input=name, seed=number, ba=None, averages=None, train=None,
                           reason=problems.get('all') or problems.get(key, ''))
                if folds and len(parts) == len(folds):
                    matrix = sum(m for m, _ in parts)
                    row.update(ba=100 * float(old.scores(matrix)[0]), averages=int(matrix.sum()),
                               train=float(np.mean([n for _, n in parts])))
                rows.append(row)
    words = [dict(condition=c, seed=number, **r) for c, parts in tests.items()
             for r in class_summary(study, np.concatenate(parts))]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(scores=rows, words=words)))
    temp.replace(path)


def finished(path):
    # A disconnect can leave an empty or cut file on Drive.
    try:
        return bool(json.loads(path.read_text()))
    except (OSError, ValueError):
        return False


def summarize(parts, seeds):
    """A seed counts only when all of its three folds could be scored."""
    scores, words = [], []
    for (dataset, target, split), paths in parts.items():
        for path in paths:
            saved = json.loads(path.read_text())
            where = dict(dataset=dataset, target=target, split=split)
            scores += [dict(**where, **r) for r in saved['scores']]
            words += [dict(**where, **r) for r in saved['words']]
    result = []
    for key, rows in pd.DataFrame(scores).groupby(KEYS, sort=False):
        good = rows[pd.to_numeric(rows.ba).notna()].astype(dict(ba=float, averages=float, train=float))
        reasons = rows.loc[~rows.index.isin(good.index), 'reason']
        result.append(dict(zip(KEYS, key), ba_mean=good.ba.mean(), ba_sd=good.ba.std(), n_seeds=len(good),
                           n_averages=good.averages.mean(), n_train=good.train.mean(),
                           status='completed' if len(good) == seeds else 'partial' if len(good) else 'unavailable',
                           reason=f'{len(reasons)} of {seeds} seeds: {reasons.mode().iloc[0]}' if len(reasons) else ''))
    group = ['dataset', 'target', 'split', 'condition', 'class']
    balance_table = pd.DataFrame(words).groupby(group, sort=False)[
        ['trials', 'length_mean', 'logfreq_mean', 'position_mean']].mean().reset_index()
    return pd.DataFrame(result)[COLUMNS].round(4), balance_table.round(4)


def compare(scores, old=OLD):
    """The normal and removed runs repeat old ones, so they should land on the old numbers."""
    table = scores[scores.split == 'reader'].set_index(['dataset', 'target', 'condition', 'input', 'K']).ba_mean
    rows = [dict(dataset=d, target=t, condition=c, input=i, K=k, old=value, new=round(table[d, t, c, i, k], 2))
            for d, t, c, i, values in old for k, value in values.items() if (d, t, c, i, k) in table.index]
    frame = pd.DataFrame(rows, columns=['dataset', 'target', 'condition', 'input', 'K', 'old', 'new'])
    print('\nCheck against the old run (unseen readers)')
    print(frame.to_string(index=False))
    off = frame[~((frame.new - frame.old).abs() <= .5)]
    print(f'WARNING: {len(off)} scores differ from the old run by more than 0.5' if len(off)
          else 'All within 0.5 of the old run', flush=True)
    return rows


def run(thesis, seeds=common.SEEDS, sizes=None, languages=LANGUAGES, targets=TARGETS, splits=SPLITS, jobs=None,
        C=1, number=1):
    import sentiment_averaging_experiments as old
    from word_sentiment_eeg.common import digest
    sizes = list(sizes or old.K)
    out = common.output_folder(thesis, NAME)
    meta, data = common.classification_inputs(thesis)
    # Changed labels, words or EEG get a new folder, so old seeds are never mixed in.
    version = digest([1, list(map(str, sizes)), POSITION_PARTS, digest(meta.to_csv(index=False).encode()),
                      *[digest(np.ascontiguousarray(data[k]).tobytes()) for k in ('post', 'pre', 'nuisance')]])[:12]
    parts, dropped = {}, []
    total = len(languages) * len(targets) * len(splits)
    for dataset in languages:
        for target in targets:
            study = load_study(meta, data, dataset, target)
            missing = int((word_cells(study.nuisance) < 0).sum())
            counts = {label: int((study.y == i).sum()) for i, label in enumerate(study.classes)}
            dropped.append(dict(dataset=dataset, target=target, trials=counts, without_all_three_properties=missing))
            print(f'{dataset} {target}: {counts}, {missing} trials miss a word property (left out of balanced only)',
                  flush=True)
            for split in splits:
                paths = [out / 'parts' / version / f'{dataset}_{target}_{split}_{s}.json' for s in range(seeds)]
                todo = [s for s, path in enumerate(paths) if not finished(path)]
                Parallel(n_jobs=jobs or min(2, os.cpu_count() or 1))(
                    delayed(run_seed)(study, split, s, sizes, paths[s], C) for s in todo)
                parts[dataset, target, split] = paths
                print(f'  {len(parts)}/{total} {split}: {len(todo)} seeds run, {seeds - len(todo)} already saved',
                      flush=True)
    scores, words = summarize(parts, seeds)
    common.save(out, 'scores.csv', scores)
    common.save(out, 'balance.csv', words)
    status = scores.status.value_counts().to_dict()
    print('Rows by status:', status)
    notes = dict(seeds=seeds, C=C, average_sizes=list(map(str, sizes)), test='3 folds, scores pooled over the folds of a seed',
                 score='balanced accuracy in percent, mean over seeds in which all folds could be scored',
                 n_averages='test averages in all 3 folds', n_train='training averages in one fold, at most 10000',
                 balanced='same number of trials per class for each reader, word length, count in the dataset and '
                          f'position (sentence cut in {POSITION_PARTS} parts), separately in training and test',
                 cut='normal trials cut at random to as many per reader and class as in balanced',
                 balance_table='test trials of all 3 folds, mean over seeds',
                 reading_removed='with large averages the regression also takes away real sentiment effects, because the '
                                 'class means and the word property means nearly coincide; compare balanced with cut there. '
                                 'With max40 it can also land a few points above chance without any sentiment effect; '
                                 'use 40 instead',
                 trials=dropped, status=status, check_with_old_run=compare(scores, OLD if C == 1 else OLD_STRONG))
    return common.finish(out, number, notes)


def show(thesis):
    try:
        from IPython.display import display
    except ImportError:
        def display(table):
            print(table.to_string())
    out = common.output_folder(thesis, NAME)
    scores = pd.read_csv(out / 'scores.csv', dtype={'K': str})
    words = pd.read_csv(out / 'balance.csv')
    sizes = [k for k in ('1', '10', '20', '40', 'max40') if k in set(scores.K)]
    for split in ('reader', 'sentence'):
        part = scores[scores.split.eq(split) & scores.K.isin(sizes)]
        if part.empty:
            continue
        print(f'\nUnseen {split}s. Balanced accuracy, mean of the seeds, by number of averaged trials')
        table = part.pivot(index=['dataset', 'target', 'condition', 'input'], columns='K', values='ba_mean')
        order = pd.MultiIndex.from_frame(part[table.index.names].drop_duplicates())
        display(table.reindex(order)[sizes].round(1))
    print('\nWords in each class (unseen readers, test trials)')
    display(words[words.split == 'reader'].drop(columns='split').round(2))
