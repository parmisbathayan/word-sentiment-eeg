"""RSA on task 1 with and without held-out readers, and with and without a limit on averages per reader."""
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import common

# the first VAE run asked torch for repeatable results, which on a GPU needs this
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

NAME = 'rsa_all_readers'
WINDOWS = {'full': 'full_0_800', 'w200': 'window_200_400'}
TARGETS = ['neutral_nonneutral', 'sentiment_binary']
# name here, name in the first run, similarity measure
INPUTS = [('eeg', 'features', 'pearson'), ('pca', 'pca', 'cosine'), ('vae', 'vae_average_embeddings', 'cosine')]
ALL = 'all_data_descriptive'
VERSIONS = {'held_out': ['reader_fold1', 'reader_fold2', 'reader_fold3'], 'all_readers': [ALL]}
# most averages of 40 trials per reader and label; the first run used 4
LIMITS = {'4': 4, 'none': 10 ** 6}
KEYS = ['version', 'limit', 'target', 'window', 'input', 'pair']
EPOCHS = 60


def readers_of(meta, folds, mode):
    """Trials the models learned from, trials used to stop the VAE, and trials that go into the RSA."""
    import cross_dataset_rsa_core as core
    if mode == ALL:
        everyone = np.arange(len(meta))
        return everyone, core.validation_readers(meta, everyone)[1], everyone
    fold = int(mode[-1]) - 1
    fit, val = core.validation_readers(meta, np.flatnonzero(folds != fold))
    return fit, val, np.flatnonzero(folds == fold)


def vae_input(meta, post, fit, val, mode, view):
    """Seed, scaled EEG, the trials that fit the scaling, and the trials that stop the VAE, as in the first run."""
    import cross_dataset_rsa_core as core
    ds, seed = meta.dataset.astype(str).to_numpy(), core.stable_seed(core.SEED, mode, view)
    X, sample = core.input_view(post, view), core.balanced_sample(meta, fit, 12000, seed)
    z = core.SharedTransform().fit(X[sample], ds[sample]).transform(X, ds)
    return ds, seed, z, sample, core.balanced_sample(meta, val, 3000, seed + 1)


def models(meta, post, pre, fit, val, mode, view, source):
    """Scaled EEG, PCA and VAE embedding from the first run. Only a missing VAE is trained again."""
    import cross_dataset_rsa as old
    import cross_dataset_rsa_core as core
    from cross_dataset_rsa_regroup_test import restore
    try:
        z, pca, _, embedded, _ = restore(meta, post, pre, fit, val, mode, view, source,
                                         old.read(source / 'complete.json'), 'cpu')
        return z, pca, embedded, 'saved'
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        reason = f'{type(error).__name__}: {error}'
    print(f'  Saved VAE {mode}/{view} not usable, training it again. {reason}', flush=True)
    ds, seed, z, sample, check = vae_input(meta, post, fit, val, mode, view)
    pca = core.PCA(n_components=min(8, z.shape[1] - 1), svd_solver='full').fit(z[sample])
    vae, _ = core.train_vae(z[fit], z[check], ds[fit], ds[check], seed, EPOCHS, 'cpu')
    return z, pca, core.embeddings(vae, z, 'cpu'), 'trained again. ' + reason


def first_run(source):
    table = pd.read_csv(source / 'results.csv')
    table = table[table.input.isin(WINDOWS.values()) & table.target.isin(TARGETS)]
    return table.set_index(['mode', 'input', 'target', 'representation', 'matrix', 'regrouping']).rsa_rho.to_dict()


def edge_score(edge):
    """The RSA score itself, from the same rank sums that the shuffled scores use."""
    labels, counts = np.array(edge['labels']), np.array(edge['counts'], float)
    different = labels[edge['left']] != labels[edge['right']]
    total = counts[different].sum()
    return float(np.array(edge['rank_sums'])[different].sum()
                 / (edge['norm'] * np.sqrt(total - total ** 2 / edge['entries'])))


def score_mode(mode, meta, post, pre, folds, labels, source, swaps, regroupings):
    """RSA scores and summed shuffled scores for one set of models. The labels only come in after the models."""
    import cross_dataset_rsa as old
    import cross_dataset_rsa_core as core
    from cross_dataset_rsa_regroup_test import edge_null, rank_edges
    fit, val, test = readers_of(meta, folds, mode)
    before = first_run(source)
    rows, nulls = [], {}
    for window, view in WINDOWS.items():
        z, pca, embedded, origin = models(meta, post, pre, fit, val, mode, view, source)
        for target, (y, classes) in labels.items():
            seed = core.stable_seed(core.SEED, target)
            for limit, most in LIMITS.items():
                for repeat in range(regroupings):
                    # same seed, so the averages of the limited version are also in the one without a limit
                    groups, gm, few = core.exact_groups(meta, y, test[y[test] >= 0], 40, most, core.stable_seed(
                        core.SEED, target, mode, repeat), range(classes))
                    per_reader = gm.groupby(['dataset', 'reader']).size()
                    eeg = core.average(z, groups)
                    vectors = dict(eeg=eeg, pca=pca.transform(eeg).astype(np.float32),
                                   vae=core.average(embedded, groups))
                    for name, old_name, metric in INPUTS:
                        for a, b in old.PAIRS:
                            key = limit, target, window, name, f'{a}_{b}'
                            edge = rank_edges(vectors[name], gm, a, b, metric)
                            nulls[key] = nulls.get(key, 0) + edge_null(edge, swaps, seed)
                            saved = before.get((mode, view, target, old_name, key[-1], repeat)) if limit == '4' else None
                            rows.append(dict(zip(KEYS[1:], key), mode=mode, regrouping=repeat, rho=edge_score(edge),
                                             first_run=saved, n_left=int(per_reader[a].sum()),
                                             n_right=int(per_reader[b].sum()), cells=edge['entries'],
                                             left_per_reader_min=int(per_reader[a].min()),
                                             left_per_reader_max=int(per_reader[a].max()),
                                             right_per_reader_min=int(per_reader[b].min()),
                                             right_per_reader_max=int(per_reader[b].max()),
                                             readers_left_out=len(few), vae=origin))
    return rows, nulls


def finished(folder, mode, make):
    """Scores as json and shuffled scores as npz, so a stopped run can go on."""
    table, shuffled = folder / f'{mode}.json', folder / f'{mode}.npz'
    if table.is_file():
        print('Already done:', mode, flush=True)
        with np.load(shuffled) as saved:
            return json.loads(table.read_text()), {tuple(k.split('|')): saved[k] for k in saved.files}
    start = time.time()
    rows, nulls = make()
    np.savez(shuffled, **{'|'.join(k): v for k, v in nulls.items()})
    temp = table.with_suffix('.tmp')
    temp.write_text(json.dumps(rows))
    temp.replace(table)
    print(f'Finished {mode} in {time.time() - start:.0f} s', flush=True)
    return rows, nulls


def loss_curves(X, validation, datasets, seed, epochs, device):
    """The training of cross_dataset_rsa_core.train_vae, step by step the same, with the loss kept in parts.

    The extra measurement at the end of an epoch draws no random numbers, so the next epoch is not changed.
    """
    import random
    import torch
    import cross_dataset_rsa_core as core
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model = core.make_vae(X.shape[1], min(8, X.shape[1] - 1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    x = torch.as_tensor(X, dtype=torch.float32, device=device)
    vx = torch.as_tensor(validation, dtype=torch.float32, device=device)
    names, counts = np.unique(datasets, return_counts=True)
    share = {d: len(datasets) / (len(names) * n) for d, n in zip(names, counts)}
    weights = torch.as_tensor(np.array([share[d] for d in datasets], np.float32), device=device)

    best, bad, history = float('inf'), 0, []
    for epoch in range(epochs):
        if bad >= 8:
            break
        model.train()
        order = np.random.default_rng(core.stable_seed(seed, epoch)).permutation(len(X))
        steps = []
        for begin in range(0, len(order), 256):
            batch, w = x[order[begin:begin + 256]], weights[order[begin:begin + 256]]
            optimizer.zero_grad()
            rebuilt, mu, lv = model(batch)
            mse = (((rebuilt - batch) ** 2).mean(1) * w).mean()
            kl = (-.5 * (1 + lv - mu.square() - lv.exp()).mean(1) * w).mean()
            loss = mse + .05 * kl
            if not torch.isfinite(loss):
                raise RuntimeError('The VAE loss is not finite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            steps.append([float(v.detach().cpu()) for v in (loss, mse, kl)])
        model.eval()
        with torch.no_grad():
            mu, lv = model.encode(vx)
            val_mse = float(((model.decoder(mu) - vx) ** 2).mean().cpu())
            val_kl = float((-.5 * (1 + lv - mu.square() - lv.exp())).mean().cpu())
            clean = float((((model.decoder(model.encode(x)[0]) - x) ** 2).mean(1) * weights).mean().cpu())
        train_loss, train_mse, train_kl = np.mean(steps, axis=0).tolist()
        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_mse=train_mse, train_kl=train_kl,
                            train_mse_no_noise=clean, val_mse=val_mse, val_kl=val_kl))
        if val_mse + .05 * val_kl < best - 1e-5:
            best, bad = val_mse + .05 * val_kl, 0
        else:
            bad += 1
    return history


def loss_part(data, source, parts, epochs):
    """Train the six held-out VAEs again, only for their loss curves, and compare with the saved curves."""
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    before = json.loads((source / 'protocol.json').read_text())
    rows, checks = [], []
    for window, view in WINDOWS.items():
        for mode in VERSIONS['held_out']:
            path = parts / f'loss_{mode}_{window}_{epochs}_{device}.json'
            if not path.is_file():
                d = data()
                fit, val, _ = readers_of(d['meta'], d['folds'], mode)
                ds, seed, z, _, check = vae_input(d['meta'], d['post'], fit, val, mode, view)
                start = time.time()
                history = loss_curves(z[fit], z[check], ds[fit], seed, epochs, device)
                path.write_text(json.dumps(history))
                print(f'Loss curve {mode} {window}: {len(history)} epochs in {time.time() - start:.0f} s', flush=True)
            new = json.loads(path.read_text())
            old = json.loads((source / f'models/{mode}/{view}/history.json').read_text())
            both = list(zip(new, old))
            checks.append(dict(window=window, fold=int(mode[-1]), epochs=len(new), epochs_first_run=len(old),
                               train_loss=max(abs(a['train_loss'] - b['train_loss']) for a, b in both),
                               val_mse=max(abs(a['val_mse'] - b['validation_mse']) for a, b in both)))
            rows += [dict(window=window, fold=int(mode[-1]), **r) for r in new]
    worst = {k: max(c[k] for c in checks) for k in ('train_loss', 'val_mse')}
    same = max(worst.values()) < 1e-4 and all(c['epochs'] == min(epochs, c['epochs_first_run']) for c in checks)
    versions = [str(before.get('software', {}).get('torch')), str(getattr(torch, '__version__', None))]
    notes = dict(repeats_first_run=same, largest_difference=worst, device_first_run=before.get('device'), device_now=device,
                 torch_first_run=versions[0], torch_now=versions[1], models=checks,
                 parts_add_up_within=max(abs(r['train_mse'] + .05 * r['train_kl'] - r['train_loss']) for r in rows),
                 use='only for the curves, the RSA uses the saved models')
    if not same:
        reason = []
        if before.get('device') != device:
            reason.append(f'the first run used {before.get("device")} and this one {device}, which draw different random numbers')
        if versions[0] != versions[1]:
            reason.append('the torch version is different')
        notes['why_not_identical'] = '; '.join(reason) or 'unknown, same device and torch version'
    print(f'Loss curves: largest difference from the first run {worst}, repeated: {same}', flush=True)
    if not same:
        print('The curves are not identical to the first run:', notes['why_not_identical'], flush=True)
    return rows, notes


def combine(detail, nulls):
    """Mean over matrices and regroupings, as before. The shuffled scores are averaged the same way."""
    rows = []
    for key, part in detail.groupby(KEYS, sort=False):
        version, rest = key[0], key[1:]
        null = sum(nulls[mode][rest] for mode in VERSIONS[version]) / len(part)
        each = part.groupby('regrouping').rho.mean()
        one = part[part.regrouping == 0]
        rows.append(dict(zip(KEYS, key), rho=part.rho.mean(), rho_low=each.min(), rho_high=each.max(),
                         p=common.two_sided(part.rho.mean(), null), q=np.nan, matrices=len(one),
                         rows_left=one.n_left.sum(), rows_right=one.n_right.sum(), cells=one.cells.sum(),
                         **{f'{side}_per_reader_{end}': getattr(one[f'{side}_per_reader_{end}'], end)()
                            for side in ('left', 'right') for end in ('min', 'max')}))
    table = pd.DataFrame(rows)
    for _, mine in table.groupby(['version', 'limit']):
        table.loc[mine.index, 'q'] = common.fdr(mine.p)
        table.loc[mine.index, 'tests_in_q'] = len(mine)
    table['tests_in_q'] = table.tests_in_q.astype(int)
    return table


def run(thesis, swaps=9999, regroupings=3, loss_epochs=EPOCHS):
    folder = common.output_folder(thesis, NAME)
    parts = folder / f'parts_{swaps}_{regroupings}'
    parts.mkdir(exist_ok=True)
    source = Path(thesis) / common.BASE / 'cross_dataset_rsa_task1'
    loaded = {}

    def data():
        import cross_dataset_rsa as old
        import cross_dataset_rsa_core as core
        if not loaded:
            meta, post, pre, _ = common.rsa_inputs(thesis)
            labels = {}
            for target in TARGETS:
                y, classes, _ = old.target_labels(Path(thesis), meta, target)
                labels[target] = y, len(classes)
            loaded.update(meta=meta, post=post, pre=pre, folds=core.reader_folds(meta), labels=labels)
        return loaded

    def make(mode):
        inputs = data()
        print('Scoring', mode, flush=True)
        return score_mode(mode, source=source, swaps=swaps, regroupings=regroupings, **inputs)

    detail, nulls = [], {}
    for version, modes in VERSIONS.items():
        for mode in modes:
            rows, nulls[mode] = finished(parts, mode, lambda: make(mode))
            detail += [dict(version=version, **r) for r in rows]
    detail = pd.DataFrame(detail)

    limited = detail[detail.limit.eq('4')]
    gap = (limited.rho - limited.first_run.astype(float)).abs()
    worst = float(gap.max())
    print(f'Largest difference from the scores of the first run: {worst:.6f}', flush=True)
    if gap.isna().any() or worst > 1e-3:
        print('WARNING: the scores of the first run did not come out again. Check this before using the new p-values.')
    notes = dict(swaps=swaps, regroupings=regroupings, trials_per_average=40,
                 largest_difference_from_first_run=worst, scores_not_in_first_run=int(gap.isna().sum()),
                 held_out='models learned from other readers; 3 separate matrices with 4 readers per language',
                 all_readers='models learned from all 24 readers, also the ones in the RSA; one matrix with 12 readers per language',
                 vae=detail.groupby(['mode', 'window']).vae.first().unstack().to_dict('index'),
                 vae_stopping='the all-readers VAE was stopped with two readers that were also in its training data',
                 limit='most averages per reader and label: 4 as in the first run, or none. Without a limit a reader still '
                       'has the same number of averages in both labels, but readers with more trials count more',
                 test='labels swapped for whole readers, two-sided; q is FDR over the tests of one version and one limit '
                      '(tests_in_q)',
                 not_tested='the differences between versions or limits',
                 readers_left_out=int(detail.readers_left_out.max()))
    common.save(folder, 'rsa_versions.csv', combine(detail, nulls))
    common.save(folder, 'rsa_versions_detail.csv', detail)
    common.finish(folder, 5, notes)

    # the RSA results are safe in the zip now
    try:
        curves, notes['vae_loss'] = loss_part(data, source, parts, loss_epochs)
        common.save(folder, 'vae_loss.csv', curves)
    except Exception as error:
        traceback.print_exc()
        print('WARNING: no loss curves. The RSA results are complete.', flush=True)
        notes['vae_loss'] = f'failed: {type(error).__name__}: {error}'
    return common.finish(folder, 5, notes)


def show(thesis):
    try:
        from IPython.display import display
    except ImportError:
        display = print
    folder = common.output_folder(thesis, NAME)
    table = pd.read_csv(folder / 'rsa_versions.csv', dtype={'limit': str}, keep_default_na=False)
    notes = json.loads((folder / 'notes.json').read_text())
    with pd.option_context('display.width', 200, 'display.max_columns', 30, 'display.max_rows', 100, 'display.precision', 3):
        order = [(limit, version) for limit in LIMITS for version in VERSIONS]
        for target in TARGETS:
            for value in ('rho', 'p', 'q'):
                print(f'\n{target}: {value} (limit of averages per reader and label, version)')
                display(table[table.target.eq(target)].pivot(index=['pair', 'window', 'input'],
                                                             columns=['limit', 'version'], values=value)[order])
        print('\nSize of the matrices (rows and cells added up over the matrices of one version)')
        sizes = table.drop_duplicates(['version', 'limit', 'target', 'pair'])
        display(sizes[['version', 'limit', 'target', 'pair', 'matrices', 'rows_left', 'rows_right', 'cells',
                       'left_per_reader_min', 'left_per_reader_max', 'right_per_reader_min', 'right_per_reader_max']])
    print('Largest difference from the first run:', round(notes['largest_difference_from_first_run'], 6))
    loss = notes['vae_loss']
    if isinstance(loss, str):
        print('VAE loss curves', loss)
        return
    print('\nLast epoch of each VAE, loss in parts (repeats the first run: %s)' % loss['repeats_first_run'])
    display(pd.read_csv(folder / 'vae_loss.csv').groupby(['window', 'fold']).tail(1).round(4))
