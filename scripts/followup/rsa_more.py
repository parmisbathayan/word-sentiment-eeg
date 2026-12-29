"""More RSA on task 1: shared sentences, 100 ms steps, and one score per reader."""
import difflib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import common

NAME = 'rsa_more'
LANGUAGES = ('teco', 'zuco')
PAIRS = [('teco', 'teco'), ('zuco', 'zuco'), ('teco', 'zuco')]
TARGETS = ['neutral_nonneutral', 'sentiment_binary', 'content_function', 'fixation_200']
MAIN = TARGETS[:2]
CLASS_OF = {-1: 'negative', 0: 'neutral', 1: 'positive'}

# Raw EEG, 0-800 ms, from EEG_RSA_Task1_All_Results_v5.xlsx (3 reader folds x 3 regroupings)
OLD_FULL = {
    ('neutral_nonneutral', 'teco_teco'): 0.06919877771360403,
    ('neutral_nonneutral', 'zuco_zuco'): 0.0015087419847276977,
    ('neutral_nonneutral', 'teco_zuco'): -0.03323331365917317,
    ('sentiment_binary', 'teco_teco'): 0.011528746599327242,
    ('sentiment_binary', 'zuco_zuco'): -0.012581550806898777,
    ('sentiment_binary', 'teco_zuco'): -0.00789604053905587,
}


def kept(path, make):
    """Load a finished part, or make it and save it."""
    if path.is_file():
        print('Already done:', path.stem, flush=True)
        return json.loads(path.read_text())
    start = time.time()
    part = make()
    part['seconds'] = round(time.time() - start, 1)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(part))
    temp.replace(path)
    print(f'Finished {path.stem} in {part["seconds"]:.0f} s', flush=True)
    return part


class Data:
    """Trials are loaded only when some part still has to be made."""

    def __init__(self, thesis):
        self.thesis = Path(thesis)
        self.loaded = None
        self.labels = {}

    def get(self):
        if self.loaded is None:
            import cross_dataset_rsa_core as core
            meta, post, pre, proof = common.rsa_inputs(self.thesis)
            spec = proof['feature_spec']
            post_ms = [list(w) for w in spec['post_windows_ms']]
            pre_ms = [list(w) for w in spec['pre_windows_ms']]
            if (len(spec['regions']) != 6 or post_ms != [[a, a + 100] for a in range(0, 800, 100)]
                    or pre_ms != [[-200, -100], [-100, 0]]):
                raise ValueError('The saved EEG values are not 6 regions x 8 steps after and 2 before the look')
            # values are stored region by region, time steps next to each other
            by_step = {start: pre.reshape(-1, 6, 2)[:, :, i] for i, (start, _) in enumerate(pre_ms)}
            by_step.update({start: post.reshape(-1, 6, 8)[:, :, i] for i, (start, _) in enumerate(post_ms)})
            views = dict(full=core.input_view(post, 'full_0_800'), w200=core.input_view(post, 'window_200_400'), pre=pre)
            if not np.array_equal(views['w200'].reshape(-1, 6, 2)[:, :, 0], by_step[200]):
                raise ValueError('The 200-400 ms input and the 200 ms step do not match')
            self.loaded = meta, views, by_step
        return self.loaded

    def target(self, name):
        if name not in self.labels:
            import cross_dataset_rsa as rsa
            y, classes, _ = rsa.target_labels(self.thesis, self.get()[0], name)
            self.labels[name] = y, len(classes)
        return self.labels[name]


# Shared sentences

def flag(values):
    return values.astype(str).str.strip().str.lower().isin(['true', '1', 'yes', 'control'])


def letters(text):
    return re.sub('[^a-z0-9]', '', str(text).lower())


def link_sentences(thesis, annotations):
    """TeCo sentences with their English original, checked by sentiment label and English text."""
    thesis, annotations = Path(thesis), Path(annotations)
    places = [thesis / 'gpt uploaded files/word_sentiment_eeg/teco/word_labels.csv',
              thesis / common.BASE / 'teco_v1_word_erp_compact/word_labels.csv']
    path = next((p for p in places if p.is_file()), None)
    if path is None:
        raise FileNotFoundError('TeCo word_labels.csv not found in: ' + ', '.join(map(str, places)))
    columns = ['sentence_id_teco', 'sentence_key', 'sentence_id_zuco', 'original_sentence_label', 'is_control']
    teco = pd.read_csv(path, keep_default_na=False, dtype={'sentence_key': str})[columns]
    teco['is_control'] = flag(teco.is_control)
    for name in ['sentence_id_teco', 'sentence_id_zuco', 'original_sentence_label']:
        teco[name] = pd.to_numeric(teco[name], errors='coerce')
    teco = teco.drop_duplicates()
    counts = dict(teco_sentences=len(teco), teco_controls=int(teco.is_control.sum()))
    teco = teco[~teco.is_control]
    counts['teco_without_zuco_id'] = int(teco.sentence_id_zuco.isna().sum())
    teco = teco.dropna(subset=['sentence_id_zuco'])
    if teco.sentence_id_zuco.duplicated().any() or teco.duplicated(['sentence_id_teco', 'sentence_key']).any():
        raise ValueError('A TeCo sentence is linked to more than one English sentence, or the other way round')

    english = pd.read_csv(annotations / 'source_sentence_ratings.csv', dtype={'sentence_key': str})
    english = english[english.task.eq('SR')].rename(columns={'sentence_key': 'zuco_key', 'source_sentence_class': 'zuco_class'})
    shared = teco.merge(english[['sentence_id_original', 'zuco_key', 'zuco_class']],
                        left_on='sentence_id_zuco', right_on='sentence_id_original', validate='one_to_one')
    counts['teco_id_not_in_zuco'] = len(teco) - len(shared)
    shared['teco_class'] = shared.original_sentence_label.map(CLASS_OF)
    wrong = shared[shared.teco_class.ne(shared.zuco_class)]
    if not len(shared) or len(wrong):
        raise ValueError(f'The sentence link is not right: {len(wrong)} of {len(shared)} linked sentences have '
                         'different sentiment labels in TeCo and ZuCo. First ZuCo ids: '
                         f'{wrong.sentence_id_zuco.astype(int).tolist()[:10]}')
    counts['labels_agree'] = len(shared)

    counts['english_text'] = 'not checked, no file with English sentences'
    path = thesis / 'Data/teco_sentiment_labels_task1.csv'
    if path.is_file():
        table = pd.read_csv(path, keep_default_na=False)
        if 'sentence_en' in table:
            given = dict(zip(pd.to_numeric(table.sentence_id, errors='coerce'), table.sentence_en))
            source = {s['sentence_id_original']: s['text']
                      for s in json.loads((annotations / 'source_sentences.json').read_text()) if 'SR' in s['tasks']}
            ids = shared.sentence_id_zuco
            blank = np.array([not letters(given.get(i, '')) for i in ids])
            close = np.array([difflib.SequenceMatcher(None, letters(given.get(i, '')), letters(source[i]), autojunk=False).ratio()
                              for i in ids])
            differs = ~blank & (close < .8)
            counts['english_text'] = dict(same=int((~blank & ~differs).sum()), no_text=int(blank.sum()),
                                          different=ids[differs].astype(int).tolist())
            if differs.mean() > .1:
                raise ValueError(f'The sentence link is not right: the English text differs for {differs.sum()} of {len(ids)} sentences')
            if differs.any():
                print('Left out, English text differs:', counts['english_text']['different'], flush=True)
            shared = shared[~differs]
    counts['linked'] = len(shared)
    print('Sentence link:', counts, flush=True)
    return shared.reset_index(drop=True), counts


def sentence_numbers(meta, shared):
    """Row number in `shared` for every trial, -1 for trials of other sentences."""
    number = np.full(len(meta), -1)
    zuco = meta.dataset.eq('zuco').to_numpy()
    place = pd.Series(shared.index, index=shared.zuco_key)
    number[zuco] = meta.sentence_key[zuco].astype(str).map(place).fillna(-1).astype(int)
    place = {(int(a), b): i for i, a, b in zip(shared.index, shared.sentence_id_teco, shared.sentence_key)}
    ids = pd.to_numeric(meta.sentence_id_teco[~zuco], errors='coerce').fillna(-1).astype(int)
    number[~zuco] = [place.get(k, -1) for k in zip(ids, meta.sentence_key[~zuco].astype(str))]
    return number


def reader_means(X, meta, number, language, n):
    """readers x sentences x values, every value first scaled over the trials of its reader."""
    rows = np.flatnonzero(meta.dataset.eq(language).to_numpy() & (number >= 0))
    subject = meta.subject.iloc[rows].astype(str).to_numpy()
    out = np.full((len(set(subject)), n, X.shape[1]), np.nan)
    for r, name in enumerate(sorted(set(subject))):
        mine = rows[subject == name]
        # Without this a reader's usual ERP stays in every row. Long sentences have more trials
        # and show it more clearly, so matrices agree even when the sentences share nothing.
        Z = np.asarray(X[mine], float)
        Z = (Z - Z.mean(0)) / Z.std(0)
        means = pd.DataFrame(Z).groupby(number[mine]).mean()
        out[r, means.index] = means.to_numpy()
    return out


def similarity_ranks(rows, upper):
    return rankdata(np.corrcoef(rows)[upper])


def without(ranks, others):
    design = np.column_stack([np.ones(len(ranks)), *others])
    return ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]


def compare_matrices(left, right, others, upper, n, shuffles, seed):
    """Mean Spearman over the splits; the same new sentence order is used for every split."""
    A = np.stack([without(a, others) for a in left])
    B = np.stack([without(b, others) for b in right])
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    square = np.zeros((len(B), n, n))
    square[:, upper[0], upper[1]] = B
    square += square.transpose(0, 2, 1)
    flat = square.reshape(len(B), -1)
    observed = float((A * B).sum(1).mean())
    rng = np.random.default_rng(seed)
    null = np.empty(shuffles)
    for i in range(shuffles):
        # Random pairs of sentences trade places. The splits reuse the same readers on both sides,
        # and a free shuffle of one side gave p < .05 in 12% of made-up data without any effect.
        drawn, order = rng.permutation(n), np.arange(n)
        one, two = drawn[:n // 2], drawn[n // 2:2 * (n // 2)]
        order[one], order[two] = two, one
        null[i] = (A * flat[:, order[upper[0]] * n + order[upper[1]]]).sum() / len(A)
    return observed, common.two_sided(observed, null)


def sentence_part(data, window, shared, shuffles, splits):
    import cross_dataset_rsa_core as core
    meta, views, _ = data.get()
    number = sentence_numbers(meta, shared)
    means = {d: reader_means(views[window], meta, number, d, len(shared)) for d in LANGUAGES}
    # each half of the readers must have every sentence, whatever the split
    seen = {d: np.isfinite(m[:, :, 0]).sum(0) for d, m in means.items()}
    keep = np.logical_and.reduce([seen[d] > (len(means[d]) + 1) // 2 for d in LANGUAGES])
    n = int(keep.sum())
    notes = dict(linked=len(shared), used=n, left_out_too_few_readers=int((~keep).sum()),
                 classes=shared.zuco_class[keep].value_counts().to_dict())
    if n < 10:
        raise ValueError(f'Only {n} shared sentences were read by more than half of the readers in both languages')
    upper = np.triu_indices(n, 1)
    words, order = {}, {}
    for d in LANGUAGES:
        rows = meta.dataset.eq(d).to_numpy() & (number >= 0)
        table = pd.DataFrame(dict(s=number[rows], words=pd.to_numeric(meta.sentence_length[rows], errors='coerce').to_numpy(),
                                  place=pd.to_numeric(meta.sentence_position[rows], errors='coerce').to_numpy()))
        middle = table.groupby('s').median().reindex(np.flatnonzero(keep))
        if middle.words.isna().any():
            raise ValueError(f'Sentence length is missing for some {d} sentences')
        words[d] = rankdata(np.abs(middle.words.to_numpy()[upper[0]] - middle.words.to_numpy()[upper[1]]))
        order[d] = middle.place.to_numpy()
        notes[d] = dict(readers=len(means[d]), readers_per_sentence_min=int(seen[d][keep].min()),
                        trials=int(np.isin(number[rows], np.flatnonzero(keep)).sum()),
                        words_per_sentence_median=float(middle.words.median()))
        means[d] = means[d][:, keep]
    notes['reading_order_rho_teco_zuco'] = float(spearmanr(order['teco'], order['zuco'])[0])

    rows = []
    for a, b in PAIRS:
        left, right = [], []
        if a == b:
            rng = np.random.default_rng(core.stable_seed(core.SEED, 'halves', a))
            for _ in range(splits):
                readers = rng.permutation(len(means[a]))
                half = len(readers) // 2
                left.append(similarity_ranks(np.nanmean(means[a][readers[:half]], axis=0), upper))
                right.append(similarity_ranks(np.nanmean(means[a][readers[half:]], axis=0), upper))
        else:
            left.append(similarity_ranks(np.nanmean(means[a], axis=0), upper))
            right.append(similarity_ranks(np.nanmean(means[b], axis=0), upper))
        for control in ['none', 'length']:
            others = [words[d] for d in sorted({a, b})] if control == 'length' else []
            rho, p = compare_matrices(left, right, others, upper, n, shuffles, core.stable_seed(core.SEED, 'sentences', a, b))
            rows.append(dict(pair=f'{a}_{b}', window=window, control=control, rho=rho, p=p, n_sentences=n,
                             n_splits=splits if a == b else 0))
            print(f'  {window} {a}_{b}, length control {control}: rho {rho:.3f}, p {p:.4f}', flush=True)
    return dict(rows=rows, notes=notes)


# 40-trial averages

def edge_score(edge):
    """Spearman between the 0/1 label model and the EEG dissimilarity, from saved rank sums."""
    labels, count = np.asarray(edge['labels']), np.asarray(edge['counts'], float)
    different = (labels[edge['left']] != labels[edge['right']]).astype(float)
    total = different @ count
    return float(different @ np.asarray(edge['rank_sums'])
                 / (edge['norm'] * np.sqrt(total - total * total / edge['entries'])))


def scaled_averages(core, X, meta, groups, gm, fitting):
    """Scaler from the fitting trials only. All values are finite, so averaging first gives the same numbers."""
    transform = core.SharedTransform().fit(X[fitting], meta.dataset.astype(str).to_numpy()[fitting])
    return transform.transform(core.average(X, groups), gm.dataset.tolist())


def short_names(meta):
    names = {}
    for d in LANGUAGES:
        subjects = sorted(meta.subject[meta.dataset.eq(d)].astype(str).unique())
        names.update({f'{d}/{s}': (d, f'R{i}') for i, s in enumerate(subjects, 1)})
    return names


def fold_edges(data, inputs, target, regroupings):
    """Rank sums for every input and language pair, over 3 reader folds and the regroupings."""
    import cross_dataset_rsa_core as core
    from cross_dataset_rsa_regroup_test import rank_edges
    meta = data.get()[0]
    y, classes = data.target(target)
    folds = core.reader_folds(meta)
    edges = {(name, a, b): [] for name in inputs for a, b in PAIRS}
    names = short_names(meta)
    skipped, left_out, averages = [], [], dict.fromkeys(LANGUAGES, 0)
    for fold in range(3):
        mode = f'reader_fold{fold + 1}'
        fit, _ = core.validation_readers(meta, np.flatnonzero(folds != fold))
        fitting = core.balanced_sample(meta, fit, 12000, core.stable_seed(core.SEED, mode, 'full_0_800'))
        test = np.flatnonzero((folds == fold) & (y >= 0))
        for repeat in range(regroupings):
            groups, gm, few = core.exact_groups(meta, y, test, 40, 4, core.stable_seed(core.SEED, target, mode, repeat), range(classes))
            if repeat == 0:   # the counts are the same in every regrouping
                left_out += [' '.join(names[f'{r["dataset"]}/{r["subject"]}']) for r in few]
                for d in LANGUAGES:
                    averages[d] += int(gm.dataset.eq(d).sum())
            for name, X in inputs.items():
                v = scaled_averages(core, X, meta, groups, gm, fitting)
                for a, b in PAIRS:
                    try:
                        edges[name, a, b].append(rank_edges(v, gm, a, b, 'pearson'))
                    except ValueError as error:
                        skipped.append(f'{target} {mode} regrouping {repeat} {a}_{b}: {error}')
    skipped = list(dict.fromkeys(skipped))
    for line in skipped:
        print('  Skipped:', line, flush=True)
    if left_out:
        print(f'  {target}: fewer than 40 trials in one label, left out: {left_out}', flush=True)
    return edges, dict(skipped=skipped, readers_left_out=left_out, averages=averages)


def same_as_before(data, regroupings):
    """The 0-800 ms scores of the first RSA run should come out again."""
    rows = []
    full = data.get()[1]['full']
    for target in MAIN:
        edges, _ = fold_edges(data, dict(full=full), target, regroupings)
        for (_, a, b), parts in edges.items():
            old = OLD_FULL[target, f'{a}_{b}']
            new = float(np.mean([edge_score(e) for e in parts])) if parts else float('nan')
            rows.append(dict(target=target, pair=f'{a}_{b}', old=old, new=new, same=bool(abs(old - new) < 1e-3)))
            print(f'  {target} {a}_{b}: before {old:.4f}, now {new:.4f}', flush=True)
    if not all(r['same'] for r in rows):
        print('WARNING: the old 0-800 ms RSA scores were not reproduced. Check this before using the new ones.', flush=True)
    return dict(rows=rows)


def time_part(data, target, shuffles, regroupings):
    import cross_dataset_rsa_core as core
    from cross_dataset_rsa_regroup_test import edge_null
    steps = data.get()[2]
    edges, notes = fold_edges(data, steps, target, regroupings)
    rows, notes['smallest_possible_p'] = [], {}
    for (start, a, b), parts in edges.items():
        row = dict(target=target, pair=f'{a}_{b}', start_ms=start, rho=float('nan'), p=float('nan'))
        if parts:
            # one seed per target: a reader is swapped the same way in every fold, regrouping and pair
            null = np.mean([edge_null(e, shuffles, core.stable_seed(core.SEED, target)) for e in parts], axis=0)
            row['rho'] = float(np.mean([edge_score(e) for e in parts]))
            row['p'] = common.two_sided(row['rho'], null)
            notes['smallest_possible_p'].setdefault(row['pair'], common.two_sided(null.max(), null))
        rows.append(row)
    return dict(rows=rows, notes=notes)


def reader_part(data, target, shuffles, regroupings):
    import cross_dataset_rsa_core as core
    from cross_dataset_rsa_regroup_test import edge_null, rank_edges
    meta, views, _ = data.get()
    y, classes = data.target(target)
    seed = core.stable_seed(core.SEED, target)
    names = short_names(meta)
    made = [core.exact_groups(meta, y, np.flatnonzero(y >= 0), 40, 4, core.stable_seed(core.SEED, target, 'every_reader', r), range(classes))
            for r in range(regroupings)]
    present = set(made[0][1].reader)
    left_out = [' '.join(names[r]) for r in names if r not in present]
    if left_out:
        print(f'  {target}: fewer than 40 trials in one label, no score for {left_out}', flush=True)

    rows, means = [], []
    reader_of = meta.reader.astype(str).to_numpy()
    for window in ['full', 'w200']:
        X, nulls = views[window], {}
        for reader, (language, short) in names.items():
            if reader not in present:
                continue
            fitting = core.balanced_sample(meta, np.flatnonzero(reader_of != reader), 12000, core.stable_seed(core.SEED, 'without', reader))
            edges = {'same': [], 'other': []}
            for groups, gm, _ in made:
                v = scaled_averages(core, X, meta, groups, gm, fitting)
                mine = gm.reader.eq(reader)
                for which in edges:
                    others = (gm.dataset.eq(language) == (which == 'same')) & ~mine
                    # rank_edges picks the two sides by the dataset column
                    side = gm.assign(dataset=np.where(mine, 'reader', np.where(others, 'others', 'unused')))
                    edges[which].append(rank_edges(v, side, 'reader', 'others', 'pearson'))
            for which, parts in edges.items():
                rho = float(np.mean([edge_score(e) for e in parts]))
                rows.append({'target': target, 'window': window, 'dataset': language, 'with': which, 'reader': short,
                             'rho': rho, 'n_averages': int(mine.sum())})
                nulls.setdefault((language, which), []).append(np.mean([edge_null(e, shuffles, seed) for e in parts], axis=0))
        for (language, which), null in nulls.items():
            scores = [r['rho'] for r in rows if (r['window'], r['dataset'], r['with']) == (window, language, which)]
            mean = float(np.mean(scores))
            means.append({'target': target, 'window': window, 'dataset': language, 'with': which, 'mean_rho': mean,
                          'p': common.two_sided(mean, np.mean(null, axis=0)), 'n_readers': len(scores),
                          'n_above_zero': int(np.sum(np.array(scores) > 0))})
    return dict(rows=rows, means=means, notes=dict(readers_without_score=left_out))


def optional(target, make):
    """The two extra targets need label files that may be missing."""
    try:
        return make()
    except (FileNotFoundError, ValueError) as error:
        if target in MAIN:
            raise
        print(f'{target} skipped: {error}', flush=True)
        return str(error)


def run(thesis, shuffles=9999, splits=20, regroupings=3):
    import cross_dataset_rsa as rsa
    folder = common.output_folder(thesis, NAME)
    parts = folder / f'parts_{shuffles}_{splits}_{regroupings}'
    parts.mkdir(exist_ok=True)
    data = Data(thesis)
    notes = dict(shuffles=shuffles, splits=splits, regroupings=regroupings, trials_per_average=40,
                 sentences={}, time={}, readers={}, skipped_targets={},
                 test='two-sided; sentences: random pairs of sentences trade places; the rest: labels swapped for whole readers',
                 sentence_scaling='every EEG value scaled within each reader before averaging',
                 before_the_look='-200 and -100 ms give the same score: the baseline (mean of -200 to 0 ms) was subtracted, '
                                 'so one step is the other with the sign flipped. Count them as one check')

    print('1. Shared sentences', flush=True)
    shared, notes['sentence_link'] = link_sentences(thesis, Path(rsa.ROOT) / 'annotations')
    rows = []
    for window in ['full', 'w200', 'pre']:
        part = kept(parts / f'sentences_{window}.json', lambda: sentence_part(data, window, shared, shuffles, splits))
        rows += part['rows']
        notes['sentences'][window] = part['notes']
    common.save(folder, 'sentence_matrices.csv', rows)

    print('2. First RSA run again, 0-800 ms', flush=True)
    notes['old_scores'] = kept(parts / 'old_scores.json', lambda: same_as_before(data, regroupings))['rows']

    print('3. RSA for every 100 ms', flush=True)
    rows = []
    for target in TARGETS:
        part = optional(target, lambda: kept(parts / f'time_{target}.json', lambda: time_part(data, target, shuffles, regroupings)))
        if isinstance(part, str):
            notes['skipped_targets'][target] = part
            continue
        frame = pd.DataFrame(part['rows'])
        frame['q'] = np.nan
        tested = frame.p.notna()
        frame.loc[tested, 'q'] = common.fdr(frame.p[tested])
        rows.append(frame)
        notes['time'][target] = part['notes']
    common.save(folder, 'rsa_time.csv', pd.concat(rows, ignore_index=True))

    print('4. One score per reader', flush=True)
    rows, means = [], []
    for target in TARGETS:
        if target in notes['skipped_targets']:
            continue
        part = kept(parts / f'readers_{target}.json', lambda: reader_part(data, target, shuffles, regroupings))
        rows += part['rows']
        means += part['means']
        notes['readers'][target] = part['notes']
    common.save(folder, 'rsa_readers.csv', rows)
    common.save(folder, 'rsa_readers_mean.csv', means)
    return common.finish(folder, 3, notes)


def show(thesis):
    try:
        from IPython.display import display
    except ImportError:
        display = print
    folder = common.output_folder(thesis, NAME)
    notes = json.loads((folder / 'notes.json').read_text())
    with pd.option_context('display.width', 200, 'display.max_columns', 30, 'display.precision', 3):
        used = notes['sentences']['full']
        print(f"Same sentences in TeCo and ZuCo: {used['used']} used, {used['left_out_too_few_readers']} left out (too few readers)")
        table = pd.read_csv(folder / 'sentence_matrices.csv', keep_default_na=False)
        display(table.pivot(index=['pair', 'control'], columns='window', values=['rho', 'p']))
        print('First RSA run again (0-800 ms)')
        display(pd.DataFrame(notes['old_scores']))
        table = pd.read_csv(folder / 'rsa_time.csv')
        print('The steps -200 and -100 ms always give the same score, because the baseline before the look was subtracted')
        for target, part in table.groupby('target', sort=False):
            print(f'{target}: RSA for each 100 ms, start in ms. q is FDR corrected over these {part.p.notna().sum()} tests')
            display(part.pivot(index='pair', columns='start_ms', values='rho'))
            display(part.pivot(index='pair', columns='start_ms', values='q'))
        print('One score per reader, mean over readers')
        display(pd.read_csv(folder / 'rsa_readers_mean.csv'))
        if notes['skipped_targets']:
            print('Skipped targets:', notes['skipped_targets'])
