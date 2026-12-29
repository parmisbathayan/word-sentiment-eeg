"""Sentiment scores from the EEG recorded only while the eyes are on the word."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import common

NAME = 'gaze_window'
LANGUAGES = ('teco', 'zuco')
TARGETS = ('neutral_nonneutral', 'sentiment_binary', 'sentiment_three_class', 'fixation_200')
SPLITS = ('reader', 'sentence')
INPUTS = ('full48', 'mean800', 'look', 'look_elec', 'pre')
END_MS = 800
KEYS = ['dataset', 'target', 'split', 'K', 'condition', 'input']
COLUMNS = KEYS + ['ba_mean', 'ba_sd', 'n_seeds', 'n_averages', 'n_train', 'status', 'reason']


def looking_means(epochs, times, durations, regions):
    """Mean from 0 ms until the eyes leave, and over all 800 ms."""
    from analyze_trial_archive import REGIONS
    after = (times >= 0) & (times < END_MS)
    total = np.cumsum(epochs[:, :, after], axis=2, dtype=np.float64)
    samples = np.maximum((times[after] < durations[:, None]).sum(axis=1), 1)
    look = total[np.arange(len(epochs)), :, samples - 1] / samples[:, None]
    whole = total[:, :, -1] / after.sum()

    def regional(values):
        return np.column_stack([values[:, regions == r].mean(axis=1) for r in REGIONS]).astype(np.float32)
    return dict(look=regional(look), mean800=regional(whole), look_elec=look.astype(np.float32))


def reader_durations(folder, state, events):
    from word_sentiment_eeg.common import file_digest
    path = folder / 'events.csv.gz'
    if file_digest(path) != state['events_sha256']:
        raise ValueError(f'Changed event table: {path}')
    table = pd.read_csv(path, keep_default_na=False, dtype={'event_id': str}, low_memory=False).set_index('event_id')
    return pd.to_numeric(table.first_fixation_duration_ms.reindex(events), errors='coerce').to_numpy(float)


def read_reader(folder, part, montage):
    """Look up the saved epochs of one reader, with the same checks as the earlier window features."""
    from analyze_trial_archive import strict_path
    from word_sentiment_eeg.trial_archive import TIMES_MS
    state = json.loads((folder / 'checkpoint.json').read_text())
    if state['status'] != 'completed':
        raise ValueError(f'Incomplete archive: {folder}')
    durations = reader_durations(folder, state, part.event_id)
    usable = np.isfinite(durations) & (durations > 0)
    checksums = {name: sha for block in state['blocks'] for name, sha in block['checksums'].items()}
    regions = montage.region.to_numpy()
    result = dict(look=np.full((len(part), 6), np.nan, np.float32), mean800=np.full((len(part), 6), np.nan, np.float32),
                  look_elec=np.full((len(part), len(montage)), np.nan, np.float32))
    files = {name: np.flatnonzero(part.epoch_file.eq(name) & usable) for name in part.epoch_file[usable].unique()}
    with ThreadPoolExecutor(4) as pool:
        blobs = pool.map(lambda name: strict_path(folder, name).read_bytes(), files)
        for (name, rows), blob in zip(files.items(), blobs):
            if hashlib.sha256(blob).hexdigest() != checksums[name]:
                raise ValueError(f'Changed epoch file: {folder / name}')
            with np.load(BytesIO(blob), allow_pickle=False) as saved:
                at = part.epoch_row.iloc[rows].astype(int).to_numpy()
                if (saved['event_id'][at].astype(str).tolist() != part.event_id.iloc[rows].tolist()
                        or saved['channel_names'].astype(str).tolist() != montage.channel.astype(str).tolist()
                        or not np.array_equal(saved['times_ms'], TIMES_MS)):
                    raise ValueError(f'Trials, electrodes or times differ: {folder / name}')
                epochs = saved['eeg_uV'][at]
            signals = [hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in epochs]
            if signals != part.signal_sha256.iloc[rows].tolist():
                raise ValueError(f'EEG differs from the prepared trials: {folder / name}')
            for key, values in looking_means(epochs, TIMES_MS, durations[rows], regions).items():
                result[key][rows] = values
    return dict(duration=durations, **result)


def saved_features(path, source):
    # None when missing, made from other inputs, or cut off by a disconnect.
    try:
        with np.load(path, allow_pickle=False) as f:
            if str(f['source']) == source:
                return {k: f[k] for k in f.files if k != 'source'}
    except (OSError, EOFError, ValueError, KeyError, BadZipFile, ZlibError):
        pass
    return None


def language_features(thesis, out, meta, dataset):
    """One small file per reader. Finished readers are not read again."""
    from word_sentiment_eeg.common import atomic_npz, digest, file_digest
    root = Path(thesis) / common.BASE / 'trial_archive_125hz'
    task = common.TASK1[dataset]
    montage = pd.read_csv(root / f'{dataset}_channel_regions.csv', keep_default_na=False)
    if 'channel' not in montage:
        montage = montage.rename(columns={'labels': 'channel'})
    chosen = meta[meta.dataset.eq(dataset) & meta.task.eq(task)
                  & meta.sentiment_three_class.isin(['negative', 'neutral', 'positive'])]
    readers = sorted(chosen.subject.unique())
    tables, arrays = [], []
    for i, reader in enumerate(readers, 1):
        part = chosen[chosen.subject == reader].reset_index(drop=True)
        folder = root / dataset / 'readers' / task / str(reader)
        path = out / 'features' / dataset / f'{reader}.npz'
        source = digest([1, END_MS, file_digest(folder / 'checkpoint.json'), part.event_id.tolist(),
                         montage[['channel', 'region']].astype(str).to_numpy().tolist()])
        saved = saved_features(path, source)
        if saved is None:
            saved = read_reader(folder, part, montage)
            atomic_npz(path, **saved, source=np.array(source))
            print(f'  {dataset} reader {i}/{len(readers)}: {len(part)} trials read', flush=True)
        tables.append(pd.DataFrame(dict(event_id=part.event_id, reader=f'R{i}', duration=saved.pop('duration'))))
        arrays.append(saved)
    return pd.concat(tables, ignore_index=True), {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}


def coverage(dataset, table):
    rows = []
    groups = [('all', table)] + list(table.groupby('reader', sort=False))
    for reader, part in groups:
        ms = part.duration
        good = ms[ms > 0]
        rows.append(dict(dataset=dataset, reader=reader, trials=len(part), missing=int(ms.isna().sum()),
                         zero_or_less=int((ms <= 0).sum()), used=len(good), capped_at_800=int((good > END_MS).sum()),
                         under_50=int((good < 50).sum()), at_least_200=int((good >= 200).sum()),
                         median_ms=round(float(good.median()), 1)))
    return rows


def load_study(meta, data, table, features, dataset, target):
    from sentiment_averaging_inputs import Study
    full = common.study(meta, data, dataset, 'neutral_nonneutral' if target == 'fixation_200' else target)
    at = pd.Index(table.event_id).get_indexer(full.meta.event_id)
    if (at < 0).any():
        raise ValueError('Some labelled trials have no looking time row')
    duration = table.duration.to_numpy()[at]
    rows = np.flatnonzero(duration > 0)
    inputs = dict(full48=full.x['regional_bins'], pre=full.x['pre_control'], **{k: v[at] for k, v in features.items()})
    y, classes = full.y, full.classes
    if target == 'fixation_200':
        y, classes = (duration >= 200).astype(int), ['short', 'long']
    return Study(full.meta, y, classes, inputs, full.nuisance).take(rows)


def one_fit(study, name, train, test, seed):
    import linguistic_targets as ling
    import sentiment_averaging_experiments as old
    model, _, fitted = old.fit_model(study.x[name], train, study.y, {}, seed)
    n = len(study.classes)
    guess = model.predict(ling.fast_means(study.x[name], test)).astype(int)
    truth = old.group_labels(test, study.y)
    return np.bincount(truth * n + guess, minlength=n * n).reshape(n, n), fitted


def run_seed(study, split, number, sizes, path):
    import sentiment_averaging_experiments as old
    seed = old.salt('outer', split, number)
    totals, problems, folds = {}, {}, []
    with threadpool_limits(limits=1):
        try:
            folds = old.split_for(study, split, seed)
        except ValueError as error:
            problems = {str(size): str(error) for size in sizes}
        for fold, (train, test, _) in enumerate(folds):
            for size in sizes:
                a = old.group_list(study.meta, study.y, train, size, old.salt(seed, fold, 'train', size))
                b = old.group_list(study.meta, study.y, test, size, old.salt(seed, fold, 'test', size))
                why = (old.lacks(a, study.y, study.classes, 'training', 1)
                       or old.lacks(b, study.y, study.classes, 'test', 2))
                if why:
                    problems.setdefault(str(size), why)
                    continue
                for name in INPUTS:
                    totals.setdefault((str(size), name), []).append(one_fit(study, name, a, b, seed))
    rows = []
    for size in map(str, sizes):
        for name in INPUTS:
            parts = totals.get((size, name), [])
            row = dict(K=size, condition='normal', input=name, seed=number, ba=None, averages=None, train=None,
                       reason=problems.get(size, ''))
            if folds and len(parts) == len(folds):
                matrix = sum(m for m, _ in parts)
                row.update(ba=100 * float(old.scores(matrix)[0]), averages=int(matrix.sum()),
                           train=float(np.mean([n for _, n in parts])))
            rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(rows))
    temp.replace(path)


def finished(path):
    # A disconnect can leave an empty or cut file on Drive.
    try:
        return bool(json.loads(path.read_text()))
    except (OSError, ValueError):
        return False


def summarize(parts, seeds):
    """A seed counts only when all of its three folds could be scored."""
    scores = [dict(dataset=dataset, target=target, split=split, **row) for (dataset, target, split), paths in parts.items()
              for path in paths for row in json.loads(path.read_text())]
    result = []
    for key, rows in pd.DataFrame(scores).groupby(KEYS, sort=False):
        good = rows[pd.to_numeric(rows.ba).notna()].astype(dict(ba=float, averages=float, train=float))
        reasons = rows.loc[~rows.index.isin(good.index), 'reason']
        result.append(dict(zip(KEYS, key), ba_mean=good.ba.mean(), ba_sd=good.ba.std(), n_seeds=len(good),
                           n_averages=good.averages.mean(), n_train=good.train.mean(),
                           status='completed' if len(good) == seeds else 'partial' if len(good) else 'unavailable',
                           reason=f'{len(reasons)} of {seeds} seeds: {reasons.mode().iloc[0]}' if len(reasons) else ''))
    return pd.DataFrame(result)[COLUMNS].round(4)


def run(thesis, seeds=common.SEEDS, sizes=None, languages=LANGUAGES, targets=TARGETS, splits=SPLITS, jobs=None):
    import sentiment_averaging_experiments as old
    from word_sentiment_eeg.common import digest
    sizes = list(sizes or old.K)
    out = common.output_folder(thesis, NAME)
    meta, data = common.classification_inputs(thesis)
    print('Averaging the saved EEG over the looking time, one file per reader', flush=True)
    tables, features, cover = {}, {}, []
    for dataset in languages:
        tables[dataset], features[dataset] = language_features(thesis, out, meta, dataset)
        cover += coverage(dataset, tables[dataset])
    common.save(out, 'coverage.csv', cover)
    print(pd.DataFrame(cover).query('reader == "all"').to_string(index=False), flush=True)
    parts, trials = {}, []
    total = len(languages) * len(targets) * len(splits)
    for dataset in languages:
        for target in targets:
            study = load_study(meta, data, tables[dataset], features[dataset], dataset, target)
            counts = {label: int((study.y == i).sum()) for i, label in enumerate(study.classes)}
            trials.append(dict(dataset=dataset, target=target, trials=counts))
            print(f'{dataset} {target}: {counts}', flush=True)
            version = digest([1, list(map(str, sizes)), study.meta.event_id.tolist(), study.y.tolist(),
                              *[digest(np.ascontiguousarray(study.x[k]).tobytes()) for k in INPUTS]])[:12]
            for split in splits:
                paths = [out / 'parts' / f'{dataset}_{target}_{split}_{version}_{s}.json' for s in range(seeds)]
                todo = [s for s, path in enumerate(paths) if not finished(path)]
                Parallel(n_jobs=jobs or min(2, os.cpu_count() or 1))(
                    delayed(run_seed)(study, split, s, sizes, paths[s]) for s in todo)
                parts[dataset, target, split] = paths
                print(f'  {len(parts)}/{total} {split}: {len(todo)} seeds run, {seeds - len(todo)} already saved',
                      flush=True)
    scores = common.save(out, 'scores.csv', summarize(parts, seeds))
    status = scores.status.value_counts().to_dict()
    print('Rows by status:', status)
    notes = dict(seeds=seeds, average_sizes=list(map(str, sizes)), test='3 folds, scores pooled over the folds of a seed',
                 score='balanced accuracy in percent, mean over seeds in which all folds could be scored',
                 n_averages='test averages in all 3 folds', n_train='training averages in one fold, at most 10000',
                 looking='mean EEG from landing on the word until the end of the first fixation, at most 800 ms',
                 inputs=dict(full48='6 regions x 8 steps of 100 ms', mean800='6 regions, mean of 0-800 ms',
                             look='6 regions, mean while looking', look_elec='each electrode, mean while looking',
                             pre='6 regions x 2 steps before the word'),
                 looking_time=[r for r in cover if r['reader'] == 'all'], trials=trials, status=status)
    return common.finish(out, 2, notes)


def show(thesis):
    try:
        from IPython.display import display
    except ImportError:
        def display(table):
            print(table.to_string())
    out = common.output_folder(thesis, NAME)
    print('Looking time (first fixation) of the used trials')
    display(pd.read_csv(out / 'coverage.csv').query('reader == "all"').drop(columns='reader'))
    scores = pd.read_csv(out / 'scores.csv', dtype={'K': str})
    sizes = [k for k in ('1', '10', '20', '40', 'max40') if k in set(scores.K)]
    for split in SPLITS:
        part = scores[scores.split.eq(split) & scores.K.isin(sizes)]
        if part.empty:
            continue
        print(f'\nUnseen {split}s. Balanced accuracy, mean of the seeds, by number of averaged trials')
        table = part.pivot(index=['dataset', 'target', 'input'], columns='K', values='ba_mean')
        order = pd.MultiIndex.from_frame(part[table.index.names].drop_duplicates())
        display(table.reindex(order)[sizes].round(1))
