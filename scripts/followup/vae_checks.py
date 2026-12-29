"""Two checks on the shared VAE: is the language visible in it, and can one language predict the other."""
import difflib
import hashlib
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

# the pinned VAE code asks torch for repeatable results, which on a GPU needs this
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

NAME = 'vae_checks'
SEED = 20261229
WINDOWS = {'full': 'full_0_800', 'w200': 'window_200_400'}
TARGETS = ['neutral_nonneutral', 'sentiment_binary']
SIZES = [1, 40]
FOLDS = 3
EPOCHS, RAMP, PATIENCE = 60, 20, 8
LIMIT = 55
ALPHAS = np.logspace(0, 5, 11)

COLUMNS = {
    'language_check': ['window', 'stage', 'K', 'ba_mean', 'ba_sd', 'n_folds', 'n_test_readers'],
    'rsa_hidden': ['target', 'pair', 'window', 'stage', 'rho', 'p'],
    'predict_language': ['direction', 'input', 'match', 'p', 'shuffled_low', 'shuffled_high', 'n_sentences'],
    'history': ['window', 'fold', 'epoch', 'train_loss', 'val_mse', 'val_kl', 'adv_loss', 'adv_ba'],
}

# "VAE: encode, then average" in the first RSA run (teco-teco, zuco-zuco, teco-zuco)
FIRST_RUN = {
    ('neutral_nonneutral', 'full'): [.0537, .0020, -.0150],
    ('neutral_nonneutral', 'w200'): [.0810, .0009, -.0098],
    ('sentiment_binary', 'full'): [.0840, -.0052, -.0280],
    ('sentiment_binary', 'w200'): [.0509, -.0249, -.0088],
}


def part(folder, name, work):
    path = folder / 'parts' / f'{name}.json'
    if path.is_file():
        print('KEEP', name, flush=True)
        return json.loads(path.read_text())
    start = time.time()
    value = work()
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value))
    temp.replace(path)
    print(f'DONE {name} ({time.time() - start:.0f} s)', flush=True)
    return json.loads(json.dumps(value))


def embedding_file(folder, stage, window, fold):
    return folder / 'parts' / f'embedding_{stage}_{window}_{fold + 1}.npy'


def save_embedding(folder, stage, window, fold, values):
    path = embedding_file(folder, stage, window, fold)
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.save(stream, values)
    temp.replace(path)


def fold_setup(meta, post, folds, fold, window):
    """Readers, scaling and seeds of one fold, the same as in the first RSA run."""
    import cross_dataset_rsa_core as c
    mode, name = f'reader_fold{fold + 1}', WINDOWS[window]
    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    fit, val = c.validation_readers(meta, train)
    seed = c.stable_seed(c.SEED, mode, name)
    ds = meta.dataset.astype(str).to_numpy()
    X = c.input_view(post, name)
    balanced = c.balanced_sample(meta, fit, 12000, seed)
    z = c.SharedTransform().fit(X[balanced], ds[balanced]).transform(X, ds)
    return SimpleNamespace(mode=mode, name=name, train=train, test=test, fit=fit, val=val, seed=seed,
                           ds=ds, z=z, check=c.balanced_sample(meta, val, 3000, seed + 1))


def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def plain_embedding(thesis, meta, post, pre, s, epochs):
    """Embedding of every trial from the saved VAE, or from the same VAE trained again."""
    import cross_dataset_rsa as old
    import cross_dataset_rsa_core as c
    import cross_dataset_rsa_regroup_test as regroup
    where = device()
    source = Path(thesis) / common.BASE / 'cross_dataset_rsa_task1'
    try:
        z, _, model, values, _ = regroup.restore(meta, post, pre, s.fit, s.val, s.mode, s.name, source,
                                                 old.read(source / 'complete.json'), where)
        saved = old.read(source / f'models/{s.mode}/{s.name}/diagnostics.json')['reconstruction_mse']
        now = c.latent_diagnostics(model, z[s.test], s.ds[s.test], meta.reader.to_numpy()[s.test],
                                   where)['reconstruction_mse']
        if abs(now - saved) > .001 * saved:
            raise ValueError(f'reconstruction error is {now:.5f}, it was {saved:.5f}')
        return values, 'saved model'
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        reason = f'{type(error).__name__}: {error}'
    print('  Saved VAE not usable, training it again.', reason, flush=True)
    model, _ = c.train_vae(s.z[s.fit], s.z[s.check], s.ds[s.fit], s.ds[s.check], s.seed, epochs, where)
    return c.embeddings(model, s.z, where), 'trained again. ' + reason


def train_hidden(X, val, datasets, val_datasets, seed, epochs, where):
    """The same VAE, plus a small classifier that guesses the language and pushes the encoder to hide it."""
    import torch
    from torch import nn
    import cross_dataset_rsa_core as c
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    latent = min(8, X.shape[1] - 1)
    model = c.make_vae(X.shape[1], latent).to(where)
    guesser = nn.Sequential(nn.Linear(latent, 32), nn.Tanh(), nn.Linear(32, 1)).to(where)
    optimizer = torch.optim.Adam([*model.parameters(), *guesser.parameters()], lr=.001, weight_decay=1e-4)

    zuco = (np.asarray(datasets) == 'zuco').astype(np.float32)
    val_zuco = np.asarray(val_datasets) == 'zuco'
    share = zuco.mean()
    x = torch.as_tensor(X, dtype=torch.float32, device=where)
    vx = torch.as_tensor(val, dtype=torch.float32, device=where)
    y = torch.as_tensor(zuco, device=where)
    # both languages count the same, as in the first VAE
    weights = torch.as_tensor(np.where(zuco == 1, .5 / share, .5 / (1 - share)).astype(np.float32), device=where)

    best, best_objective, bad, history = None, float('inf'), 0, []
    for epoch in range(1, epochs + 1):
        strength = min(1, epoch / RAMP)
        order = np.random.default_rng(c.stable_seed(seed, epoch - 1)).permutation(len(X))
        losses, guesses = [], []
        model.train()
        for begin in range(0, len(order), 256):
            rows = order[begin:begin + 256]
            batch, w = x[rows], weights[rows]
            optimizer.zero_grad()
            rebuilt, mu, lv = model(batch)
            mse = (((rebuilt - batch) ** 2).mean(1) * w).mean()
            kl = (-.5 * (1 + lv - mu.square() - lv.exp()).mean(1) * w).mean()
            loss = mse + .05 * kl
            # equal to mu, but its gradient reaches the encoder with the opposite sign
            turned = (1 + strength) * mu.detach() - strength * mu
            guess = nn.functional.binary_cross_entropy_with_logits(guesser(turned).squeeze(1), y[rows], weight=w)
            total = loss + guess
            if not torch.isfinite(total):
                raise RuntimeError('The loss is not finite')
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            guesses.append(float(guess.detach().cpu()))
        model.eval()
        with torch.no_grad():
            mu, lv = model.encode(vx)
            val_mse = float(((model.decoder(mu) - vx) ** 2).mean().cpu())
            val_kl = float((-.5 * (1 + lv - mu.square() - lv.exp())).mean().cpu())
            said_zuco = guesser(mu).squeeze(1).cpu().numpy() > 0
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_mse=val_mse, val_kl=val_kl,
                            adv_loss=float(np.mean(guesses)),
                            adv_ba=100 * float(balanced_accuracy_score(val_zuco, said_zuco))))
        if epoch % 10 == 0:
            print(f'  epoch {epoch}: validation MSE {val_mse:.4f}, language guessed {history[-1]["adv_ba"]:.1f}%',
                  flush=True)
        if epoch <= RAMP:
            continue
        objective = val_mse + .05 * val_kl
        if objective < best_objective - 1e-5:
            best_objective, bad = objective, 0
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best is None:
        raise RuntimeError('No epoch after the ramp')
    model.load_state_dict(best)
    model.eval()
    return model, history


def hidden_embedding(s, epochs):
    import cross_dataset_rsa_core as c
    where = device()
    model, history = train_hidden(s.z[s.fit], s.z[s.check], s.ds[s.fit], s.ds[s.check], s.seed, epochs, where)
    return c.embeddings(model, s.z, where), history


def reader_averages(meta, rows, size, seed):
    """Random averages of `size` trials of one reader. Trials that do not fill an average are left out."""
    rng = np.random.default_rng(seed)
    groups, left_out = [], 0
    for _, g in meta.iloc[rows].groupby('reader', sort=True):
        order = rng.permutation(g.index.to_numpy())
        n = len(order) // size
        groups.extend(order[:n * size].reshape(n, size))
        left_out += len(order) - n * size
    return np.array(groups), left_out


def language_scores(meta, vectors, s, groupings):
    import cross_dataset_rsa_core as c
    y, reader = s.ds == 'zuco', meta.reader.to_numpy()
    rows = []
    for size in SIZES:
        # with single trials every grouping would be the same
        for repeat in range(1 if size == 1 else groupings):
            a, left_a = reader_averages(meta, s.train, size, c.stable_seed(SEED, s.mode, size, repeat, 'train'))
            b, left_b = reader_averages(meta, s.test, size, c.stable_seed(SEED, s.mode, size, repeat, 'test'))
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000))
            model.fit(c.average(vectors, a), y[a[:, 0]])
            ba = balanced_accuracy_score(y[b[:, 0]], model.predict(c.average(vectors, b)))
            rows.append(dict(K=size, repeat=repeat, ba=100 * float(ba), n_train=len(a), n_test=len(b),
                             left_out=int(left_a + left_b), test_readers=len(set(reader[b[:, 0]]))))
    return rows


def summarize_language(scores):
    rows = []
    for (window, stage), by_fold in scores.items():
        for size in SIZES:
            picked = [[r for r in fold if r['K'] == size] for fold in by_fold]
            ba = [np.mean([r['ba'] for r in fold]) for fold in picked]
            rows.append(dict(window=window, stage=stage, K=size, ba_mean=float(np.mean(ba)),
                             ba_sd=float(np.std(ba, ddof=1)), n_folds=len(ba),
                             n_test_readers=sum(fold[0]['test_readers'] for fold in picked)))
    return rows


def rsa_scores(meta, y, n_classes, folds, embeddings, target, swaps, groupings):
    """RSA on 40-trial averages of the embedding, mean over folds and groupings."""
    import cross_dataset_rsa as old
    import cross_dataset_rsa_core as c
    import cross_dataset_rsa_regroup_test as regroup
    seed = c.stable_seed(c.SEED, target)
    rho, null = {pair: [] for pair in old.PAIRS}, {pair: 0 for pair in old.PAIRS}
    excluded = set()
    for fold in range(FOLDS):
        test = np.flatnonzero((folds == fold) & (y >= 0))
        for repeat in range(groupings):
            groups, gm, dropped = c.exact_groups(meta, y, test, 40, 4, c.stable_seed(
                c.SEED, target, f'reader_fold{fold + 1}', repeat), range(n_classes))
            excluded.update(f"{r['dataset']}/{r['subject']}" for r in dropped)
            v = c.average(embeddings[fold], groups)
            for pair in old.PAIRS:
                rho[pair].append(c.rsa_case(v, gm, *pair, 'cosine', 0)[0]['rsa_rho'])
                null[pair] = null[pair] + regroup.edge_null(regroup.rank_edges(v, gm, *pair, 'cosine'), swaps, seed)
    rows = [dict(target=target, pair='_'.join(pair), rho=float(np.mean(rho[pair])),
                 p=common.two_sided(np.mean(rho[pair]), null[pair] / len(rho[pair]))) for pair in old.PAIRS]
    return dict(rows=rows, readers_without_enough_trials=len(excluded))


def shared_sentences(thesis):
    """The task 1 sentences that exist in both languages, without the control sentences."""
    import cross_dataset_rsa as old
    thesis = Path(thesis)
    paths = [thesis / 'gpt uploaded files/word_sentiment_eeg/teco/word_labels.csv',
             thesis / common.BASE / 'teco_v1_word_erp_compact/word_labels.csv']
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError('TeCo word_labels.csv is in neither of: ' + ', '.join(map(str, paths)))
    words = pd.read_csv(path, dtype=str, keep_default_na=False)
    teco = words.drop_duplicates('sentence_key').copy()
    teco['words_teco'] = teco.sentence_key.map(words.groupby('sentence_key').size())
    teco = teco[~teco.is_control.str.lower().isin(['true', '1']) & teco.sentence_id_zuco.ne('')]
    teco['id'] = teco.sentence_id_zuco.astype(float).astype(int)
    teco['label'] = teco.original_sentence_label.astype(float).astype(int).map(
        {-1: 'negative', 0: 'neutral', 1: 'positive'})

    annotations = Path(old.__file__).resolve().parents[1] / 'annotations'
    zuco = pd.read_csv(annotations / 'source_sentence_ratings.csv', dtype=str)
    zuco = zuco[zuco.task.eq('SR')].copy()
    texts = {s['sentence_key']: s for s in json.loads((annotations / 'source_sentences.json').read_text())}
    zuco['id'] = zuco.sentence_id_original.astype(int)
    zuco['words_zuco'] = [len(texts[k]['words']) for k in zuco.sentence_key]
    zuco['text'] = [texts[k]['text'] for k in zuco.sentence_key]
    link = teco[['id', 'sentence_key', 'label', 'words_teco']].merge(
        zuco[['id', 'sentence_key', 'source_sentence_class', 'words_zuco', 'text']],
        on='id', suffixes=('_teco', '_zuco'), validate='one_to_one').sort_values('id', ignore_index=True)
    wrong = link[link.label != link.source_sentence_class]
    if len(wrong):
        raise ValueError(f'{len(wrong)} of {len(link)} linked sentences have different sentiment labels, '
                         f'so the link is wrong. Sentence ids: {wrong.id.tolist()[:20]}')
    if link.empty:
        raise ValueError('No TeCo sentence could be linked to a ZuCo sentence')
    notes = dict(teco_sentences=len(teco), not_in_zuco=len(teco) - len(link), same_sentiment_label=len(link),
                 english_text='not checked, no file')
    english = thesis / 'Data/teco_sentiment_labels_task1.csv'
    if english.is_file():
        table = pd.read_csv(english, dtype=str, keep_default_na=False)
        if {'sentence_id', 'sentence_en'} <= set(table):
            ids = pd.to_numeric(table.sentence_id, errors='coerce')
            notes['english_text'] = compare_text(link, dict(zip(ids, table.sentence_en)))
            link = link[~link.id.isin(notes['english_text']['different_ids'])].reset_index(drop=True)
    notes['linked'] = len(link)
    print('Shared sentences:', notes, flush=True)
    return link, notes


def compare_text(link, english):
    """The same rule as in notebook 3: a sentence whose English text clearly differs is left out."""
    def letters(text):
        return re.sub('[^a-z0-9]', '', str(text).lower())
    empty, different = [], []
    for r in link.itertuples():
        given = letters(english.get(r.id, ''))
        if not given:
            empty.append(int(r.id))
        elif difflib.SequenceMatcher(None, given, letters(r.text), False).ratio() < .8:
            different.append(int(r.id))
    if len(different) > .1 * len(link):
        raise ValueError(f'The English text differs for {len(different)} of {len(link)} linked sentences: '
                         f'{different[:20]}')
    return dict(same=len(link) - len(empty) - len(different), no_text=len(empty), different_ids=different)


def sentence_rows(meta, post, dataset, keys):
    """Average within each reader first, then over readers."""
    rows = np.flatnonzero(meta.dataset.eq(dataset) & meta.sentence_key.isin(set(keys)))
    frame = pd.DataFrame(np.asarray(post[rows], float))
    per_reader = frame.groupby([meta.sentence_key.to_numpy()[rows], meta.reader.to_numpy()[rows]]).mean()
    per_reader.index.names = ['sentence', 'reader']
    by_sentence = per_reader.groupby(level='sentence')
    return by_sentence.mean(), by_sentence.size()


def pair_wins(predicted, real):
    """Pairs of test sentences whose predictions fit their own EEG better than each other's. A tie is half."""
    p = predicted - predicted.mean(1, keepdims=True)
    r = real - real.mean(1, keepdims=True)
    fit = (p @ r.T) / np.maximum(np.outer(np.linalg.norm(p, axis=1), np.linalg.norm(r, axis=1)), 1e-12)
    own = np.diag(fit)
    i, j = np.triu_indices(len(fit), 1)
    margin = own[i] + own[j] - fit[i, j] - fit[j, i]
    return np.sum(margin > 1e-9) + .5 * np.sum(np.abs(margin) <= 1e-9), len(margin)


def match_percent(X, Y):
    wins = pairs = 0
    for train, test in KFold(5, shuffle=True, random_state=SEED).split(X):
        sx, sy = StandardScaler().fit(X[train]), StandardScaler().fit(Y[train])
        model = RidgeCV(alphas=ALPHAS).fit(sx.transform(X[train]), sy.transform(Y[train]))
        a, b = pair_wins(model.predict(sx.transform(X[test])), sy.transform(Y[test]))
        wins, pairs = wins + a, pairs + b
    return 100 * float(wins / pairs)


def predict_language(X, Y, shuffles, name):
    observed = match_percent(X, Y)
    rng = np.random.default_rng(SEED)
    null = []
    for i in range(shuffles):
        null.append(match_percent(X, Y[rng.permutation(len(Y))]))
        if (i + 1) % 250 == 0:
            print(f'  {name}: {i + 1}/{shuffles} shuffles', flush=True)
    low, high = np.percentile(null, [2.5, 97.5])
    return dict(match=observed, p=common.two_sided(observed, null), shuffled_low=float(low),
                shuffled_high=float(high), n_sentences=len(X))


def sentence_part(link, notes, meta, post, folder, shuffles):
    teco, readers_teco = sentence_rows(meta, post, 'teco', link.sentence_key_teco)
    zuco, readers_zuco = sentence_rows(meta, post, 'zuco', link.sentence_key_zuco)
    used = link[link.sentence_key_teco.isin(teco.index) & link.sentence_key_zuco.isin(zuco.index)]
    notes.update(used=len(used), without_eeg_in_both=len(link) - len(used),
                 readers_per_sentence_teco=readers_teco.describe()[['min', '50%', 'max']].tolist(),
                 readers_per_sentence_zuco=readers_zuco.describe()[['min', '50%', 'max']].tolist())
    print(f'{len(used)} sentences have EEG in both languages, {len(link) - len(used)} do not', flush=True)
    fa, en = teco.loc[used.sentence_key_teco].to_numpy(), zuco.loc[used.sentence_key_zuco].to_numpy()
    fa_words, en_words = used[['words_teco']].to_numpy(float), used[['words_zuco']].to_numpy(float)
    rows = []
    for direction, name, X, Y in [('en_to_fa', 'eeg', en, fa), ('en_to_fa', 'length', en_words, fa),
                                  ('fa_to_en', 'eeg', fa, en), ('fa_to_en', 'length', fa_words, en)]:
        label = f'predict_{direction}_{name}'
        rows.append(dict(direction=direction, input=name,
                         **part(folder, label, lambda: predict_language(X, Y, shuffles, label))))
    return rows, notes


def check_settings(folder, settings):
    path = folder / 'settings.json'
    if not path.is_file():
        path.write_text(json.dumps(settings, indent=2))
    elif json.loads(path.read_text()) != settings:
        raise ValueError(f'{folder} was made with other data or settings. Delete that folder and run again.')


def run(thesis, epochs=EPOCHS, swaps=9999, shuffles=1000, groupings=3):
    folder = common.output_folder(thesis, NAME)
    settings = dict(epochs=epochs, ramp=RAMP, patience=PATIENCE, swaps=swaps, shuffles=shuffles,
                    groupings=groupings, sizes=SIZES, windows=WINDOWS, targets=TARGETS, limit=LIMIT, seed=SEED)
    if (folder / 'notes.json').is_file():
        notes = json.loads((folder / 'notes.json').read_text())
        if notes['settings'] == settings and all((folder / f'{k}.csv').is_file() for k in COLUMNS):
            print('Everything was already finished', flush=True)
            return common.finish(folder, 4, notes)

    import cross_dataset_rsa as old
    import cross_dataset_rsa_core as c
    # first, so that a wrong sentence link stops the run before the long part
    link, link_notes = shared_sentences(thesis)
    meta, post, pre, _ = common.rsa_inputs(thesis)
    data = hashlib.sha256('\n'.join(meta.event_id).encode() + np.ascontiguousarray(post).tobytes()).hexdigest()
    check_settings(folder, dict(settings, data=data))
    folds = c.reader_folds(meta)
    notes = dict(settings=settings, trials=meta.dataset.value_counts().to_dict(),
                 readers=meta.groupby('dataset').reader.nunique().to_dict(), vae={}, decision={})
    scores, history = {}, []

    def one_stage(stage, window, s, fold, vectors):
        scores.setdefault((window, stage), []).append(
            part(folder, f'language_{stage}_{window}_{fold + 1}', lambda: language_scores(meta, vectors, s, groupings)))

    for window in WINDOWS:
        setups = [fold_setup(meta, post, folds, fold, window) for fold in range(FOLDS)]
        for fold, s in enumerate(setups):
            print(f'{window}, reader fold {fold + 1} of {FOLDS}', flush=True)

            def plain():
                values, source = plain_embedding(thesis, meta, post, pre, s, epochs)
                save_embedding(folder, 'vae', window, fold, values)
                return source
            notes['vae'][f'{window}_{fold + 1}'] = part(folder, f'vae_{window}_{fold + 1}', plain)
            one_stage('eeg', window, s, fold, s.z)
            one_stage('vae', window, s, fold, np.load(embedding_file(folder, 'vae', window, fold)))
        found = {r['K']: r['ba_mean'] for r in summarize_language({(window, 'vae'): scores[window, 'vae']})}
        text = ', '.join(f'{k} trials {v:.1f}%' for k, v in found.items())
        if max(found.values()) <= LIMIT:
            notes['decision'][window] = f'nothing to remove ({text})'
            print(f'{window}: {notes["decision"][window]}', flush=True)
            continue
        notes['decision'][window] = f'language visible ({text}), hidden version trained'
        print(f'{window}: {notes["decision"][window]}', flush=True)
        for fold, s in enumerate(setups):
            def hidden():
                values, epochs_done = hidden_embedding(s, epochs)
                save_embedding(folder, 'hidden', window, fold, values)
                return epochs_done
            for row in part(folder, f'hidden_{window}_{fold + 1}', hidden):
                history.append(dict(window=window, fold=fold + 1, **row))
            one_stage('hidden', window, s, fold, np.load(embedding_file(folder, 'hidden', window, fold)))
    del setups

    counts = {(window, r['K']): r for window in WINDOWS for r in scores[window, 'eeg'][0]}
    notes['language_units_fold1'] = {f'{window}_K{k}': {n: r[n] for n in ['n_train', 'n_test', 'left_out']}
                                     for (window, k), r in counts.items()}
    rsa, first_run, few = [], [], {}
    for target in TARGETS:
        y, classes, _ = old.target_labels(Path(thesis), meta, target)
        for window, stage in scores:
            if stage == 'eeg':
                continue
            values = [np.load(embedding_file(folder, stage, window, fold)) for fold in range(FOLDS)]
            result = part(folder, f'rsa_{target}_{stage}_{window}', lambda: rsa_scores(
                meta, y, len(classes), folds, values, target, swaps, groupings))
            few[target] = result['readers_without_enough_trials']
            rsa.extend(dict(row, window=window, stage=stage) for row in result['rows'])
            if stage == 'vae':
                for row, before in zip(result['rows'], FIRST_RUN[target, window]):
                    first_run.append(dict(target=target, window=window, pair=row['pair'], first_run=before,
                                          now=round(row['rho'], 4)))
    print('\nVAE scores next to the first RSA run\n' + pd.DataFrame(first_run).to_string(index=False), flush=True)
    if any(abs(r['now'] - r['first_run']) > .005 for r in first_run):
        print('WARNING: some VAE scores differ from the first run (expected only if the VAE was trained again)')
    notes.update(first_run=first_run, rsa_readers_without_enough_trials=few)

    predicted, notes['sentences'] = sentence_part(link, link_notes, meta, post, folder, shuffles)
    tables = dict(language_check=summarize_language(scores), rsa_hidden=rsa, predict_language=predicted,
                  history=history)
    for name, columns in COLUMNS.items():
        common.save(folder, f'{name}.csv', pd.DataFrame(tables[name], columns=columns))
    return common.finish(folder, 4, notes)


def show(thesis):
    try:
        from IPython.display import display
    except ImportError:
        display = print
    folder = common.output_folder(thesis, NAME)
    table = {name: pd.read_csv(folder / f'{name}.csv') for name in COLUMNS}
    notes = json.loads((folder / 'notes.json').read_text())
    print('TeCo or ZuCo? Balanced accuracy on unseen readers, mean of 3 reader folds (chance 50)')
    display(table['language_check'].pivot(index=['window', 'stage'], columns='K', values='ba_mean').round(1))
    for window, text in notes['decision'].items():
        print(window, '-', text)
    print('\nRSA on the embedding, 40 trials averaged, mean of 3 reader folds x 3 groupings, two-sided p')
    display(table['rsa_hidden'].pivot(index=['target', 'window', 'stage'], columns='pair',
                                      values=['rho', 'p']).round(3))
    print('\nPredict the EEG of a sentence in one language from the other language (chance 50)')
    display(table['predict_language'].round(3))
    if len(table['history']):
        print('\nLast epoch of each VAE that hides the language')
        display(table['history'].groupby(['window', 'fold']).tail(1).round(3))
