"""Fit TeCo gaze regression on continuous EEG and audit it out of sample."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from word_sentiment_eeg.common import atomic_npz, digest, file_digest, write_json
from word_sentiment_eeg.gaze import align, coefficients, sufficient_statistics
from word_sentiment_eeg.gaze_sources import TASKS, teco_files, teco_labels, teco_sentences, zuco_sentences
from word_sentiment_eeg.teco import NATIVE_HZ
from word_sentiment_eeg.teco_erp import GROUPS, READERS
from word_sentiment_eeg.three_level_erp import epoch40, preprocess40

LEFT = ('F9', 'FFT9h', 'AF7', 'F7', 'AFF7h')
RIGHT = ('F10', 'FFT10h', 'F8', 'AF8', 'AFF8h')
FOLDS = 3
VERSION = 'within_sentence_gaze_v1'
OUT = 'teco_eye_correction'
BUDGET = 600_000_000


def fold_for(text):
    # Repeated text goes to the same diagnostic fold across tasks.
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) % FOLDS


def montage(dataset):
    if dataset == 'teco':
        sys.path.insert(0, str(ROOT))
        from run_teco_erp import load_montage
        return load_montage(ROOT / 'assets/teco_montage.txt').rename(columns={'channel': 'labels'})
    from review_regions import assign_regions
    return assign_regions(pd.read_csv(ROOT / 'assets/zuco_chanlocs.csv'))


def frontal_groups(frame, dataset):
    if dataset == 'teco':
        names = frame.labels.tolist()
        return [np.array([names.index(site) for site in side]) for side in (LEFT, RIGHT)]
    from compare_task1_scalp_maps import plot_coordinates
    from types import SimpleNamespace

    xy = plot_coordinates(SimpleNamespace(montage=frame, dataset=dataset))
    frontal = xy[:, 1] >= .30
    return [np.flatnonzero(frontal & (side * xy[:, 0] >= .35)) for side in (-1, 1)]


@contextmanager
def stage(path):
    if not str(path).startswith('/content/drive/'):
        yield path
        return
    with TemporaryDirectory(prefix='gaze-source-') as folder:
        local = Path(folder) / path.name
        print(f'STAGING {path.parent.name}/{path.name} ({path.stat().st_size / 1e9:.2f} GB)', flush=True)
        shutil.copyfile(path, local)
        if local.stat().st_size != path.stat().st_size:
            raise OSError(f'Incomplete local copy of {path}')
        yield local


def source_identity(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def checkpoint(path, signature):
    if not path.is_file():
        return False
    proof = json.loads(path.with_suffix('.json').read_text()) if path.with_suffix('.json').is_file() else {}
    if proof == {'signature': signature, 'sha256': file_digest(path)}:
        print(f'KEEP VERIFIED {path.parent.name}/{path.name}', flush=True)
        return True
    return False


def save(path, signature, **arrays):
    atomic_npz(path, **arrays)
    write_json(path.with_suffix('.json'), {'signature': signature, 'sha256': file_digest(path)})


def aligned_sentences(path, dataset, task, hz, lookup=None):
    with stage(path) as local:
        stream = teco_sentences(local, task, lookup) if dataset == 'teco' else zuco_sentences(local)
        for position, key, raw, words, candidates, labels in stream:
            if position % 20 == 0:
                print(f'  {path.parent.name}/{task}: reading sentence {position + 1}', flush=True)
            if raw is None or raw.shape[1] < hz // 2 or not np.isfinite(raw).all():
                yield position, key, None, None, [], [], labels
                continue
            # ET for TeCo is documented in milliseconds. ZuCo clock units must
            # be established by the matched EEG starts in each sentence.
            gaze, onsets = align(raw, words, hz, ('ms',) if dataset == 'teco' else ('ms', 's', 'us'))
            yield position, key, raw, gaze, onsets, candidates, labels


def fit_recording(path, task, reader, target, code):
    print(f'FIT {task}/{reader}', flush=True)
    signature = digest([code, source_identity(path), task, reader, 'fit'])
    if checkpoint(target, signature):
        return signature
    xx, xy = np.zeros((FOLDS, 2, 2)), np.zeros((FOLDS, 2, 126))
    counts = np.zeros(FOLDS, dtype=int)
    for _, key, raw, gaze, *_ in aligned_sentences(path, 'teco', task, NATIVE_HZ):
        if gaze is None:
            continue
        fold = fold_for(key)
        a, b = sufficient_statistics(raw, gaze)
        xx[fold] += a
        xy[fold] += b
        counts[fold] += 1
    if not counts.sum():
        raise ValueError(f'{task}/{reader}: no sentences with a verified EEG–gaze alignment')
    save(target, signature, xx=xx, xy=xy, counts=counts)
    print(f'  {task}/{reader}: {counts.sum()} aligned sentences used for fitting', flush=True)
    return signature


def fit_reader(paths):
    xx, xy, counts = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            xx.append(f['xx'])
            xy.append(f['xy'])
            counts.append(f['counts'])
    xx, xy, counts = np.sum(xx, axis=0), np.sum(xy, axis=0), np.sum(counts, axis=0)
    if (counts == 0).any():
        raise ValueError('At least one validation fold has no aligned sentences')
    full = coefficients(xx.sum(axis=0), xy.sum(axis=0))
    held = np.stack([coefficients(xx[np.arange(FOLDS) != fold].sum(axis=0),
                                  xy[np.arange(FOLDS) != fold].sum(axis=0)) for fold in range(FOLDS)])
    return full, held


def lateral(signal, sites):
    return signal[sites[0]].mean(axis=0) - signal[sites[1]].mean(axis=0)


def relationship(x, y):
    x, y = x - x.mean(), y - y.mean()
    xx, yy = x @ x, y @ y
    if xx <= 0 or yy <= 0:
        return np.nan, np.nan
    cross = x @ y
    return cross / np.sqrt(xx * yy), 100 * cross / xx


def first_epoch(signal, onset, hz, gaze):
    if gaze is None:
        return None
    return epoch40(signal, onset - gaze.start, hz)[0]


def analyze_recording(path, dataset, task, reader, frame, label_data, full, held, target, fit_signatures, code):
    signature = digest([code, source_identity(path), task, reader, dataset, fit_signatures, label_data[0]])
    if checkpoint(target, signature):
        return
    print(f'AUDIT AND EPOCH {dataset}/{task}/{reader}', flush=True)
    hz = NATIVE_HZ if dataset == 'teco' else 500
    ntime = int(.2 * hz) + int(.8 * hz) + 1
    sites = frontal_groups(frame, dataset)
    if min(map(len, sites)) < 2:
        raise ValueError(f'Insufficient frontal sites for {dataset}')
    channels = len(frame)
    sums = np.zeros((2, len(GROUPS), channels, ntime))
    counts = np.zeros(len(GROUPS), int)
    ramp = np.zeros((2, len(sites), ntime))
    ramp_count = 0
    rows, clocks = [], []
    examples = []
    join_counts = [0, 0]
    # Avoid losing track of valid matches outside gaze coverage.
    epoch_counts = np.zeros(7, dtype=int)
    for position, key, raw, gaze, onsets, candidates, labels in aligned_sentences(
            path, dataset, task, hz, label_data[1]):
        join_counts[0] += len(labels)
        join_counts[1] += sum(group is None for group in labels)
        fold = fold_for(key)
        row = [position, fold, 0, 0, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
        rows.append(row)
        clocks.append('')
        if gaze is None:
            continue
        row[2:6] = [gaze.anchors, gaze.inliers, len(gaze.measured), gaze.error_ms]
        row[11] = len(gaze.xy)
        clocks[-1] = gaze.clock
        start, stop = gaze.start, gaze.stop
        covered = raw[:, start:stop]
        before = preprocess40(covered, hz)
        held_beta = None if held is None else held[fold]
        heldout = None if held_beta is None else preprocess40(covered - (gaze.centered @ held_beta).T, hz)
        after = None if full is None else preprocess40(covered - (gaze.centered @ full).T, hz)
        measured = gaze.measured - start
        x = gaze.xy[measured, 0]
        y = lateral(before, sites)
        row[6:8] = relationship(x, y[measured])
        row[12] = relationship(measured, y[measured])[0] ** 2
        if heldout is not None:
            y_held = lateral(heldout, sites)
            row[8:10] = relationship(x, y_held[measured])
            row[10] = relationship(x, lateral(after, sites)[measured])[0]
        if len(examples) < 3 and np.isfinite(row[6]) and np.ptp(x) > 100:
            sample = np.arange(0, len(y), max(1, hz // 100))
            examples.append(np.stack([sample / hz, gaze.xy[sample, 0], y[sample],
                                      y_held[sample] if heldout is not None else np.full(len(sample), np.nan)]))
        if heldout is None:
            continue
        for index, (onset, candidate) in enumerate(zip(onsets, candidates, strict=True)):
            if not candidate:
                continue
            epoch_counts[0] += 1
            if onset is None:
                continue
            epoch_counts[1] += 1
            if onset - int(.2 * hz) < start or onset + int(.8 * hz) >= stop:
                continue
            epoch_counts[2] += 1
            pre = first_epoch(before, onset, hz, gaze)
            post_cv = first_epoch(heldout, onset, hz, gaze)
            post = first_epoch(after, onset, hz, gaze)
            epoch_counts[3:6] += [pre is not None, post_cv is not None, post is not None]
            if pre is not None and post_cv is not None:
                ramp += [[value[site].mean(axis=0) for site in sites] for value in (pre, post_cv)]
                ramp_count += 1
            # Use the same fixed epoch cohort for before/after map comparisons.
            if pre is None or post is None or not labels[index]:
                continue
            epoch_counts[6] += 1
            for label in labels[index]:
                ci = GROUPS.index(label)
                sums[:, ci] += [pre, post]
                counts[ci] += 1
    if not rows:
        raise ValueError(f'{dataset}/{task}/{reader}: no readable sentences')
    example_arrays = {f'example{i}': example for i, example in enumerate(examples)}
    save(target, signature, rows=np.asarray(rows), clocks=np.asarray(clocks), count=counts, sums=sums,
         ramp=ramp, ramp_count=np.array(ramp_count), epoch_counts=epoch_counts, join_counts=np.asarray(join_counts),
         **example_arrays)
    print(f'  aligned {sum(row[2] > 0 for row in rows)}/{len(rows)} sentences; diagnostic epochs {ramp_count}; '
          f'paired class counts {dict(zip(GROUPS, counts.tolist()))}; missing labels {join_counts[1]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thesis-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode', choices=['preflight', 'teco', 'zuco', 'figures'], required=True)
    parser.add_argument('--teco-tasks', nargs='+', choices=TASKS, default=TASKS)
    parser.add_argument('--readers', nargs='+')
    parser.add_argument('--teco-only', action='store_true', help='Render a verified TeCo-only diagnostic run')
    args = parser.parse_args()
    results = args.thesis_root / 'Results/word_sentiment_eeg'
    out = args.output or results / OUT
    readers = tuple(args.readers or READERS)
    if len(set(args.teco_tasks)) != len(args.teco_tasks) or len(set(readers)) != len(readers) or set(readers) - set(READERS):
        parser.error('Choose distinct tasks and known readers')
    if args.mode == 'figures':
        from render_gaze_corrected import render_outputs
        render_outputs(out, results, tuple(args.teco_tasks), readers, teco_only=args.teco_only)
        return

    if args.mode in ('preflight', 'teco'):
        files = teco_files(args.thesis_root, args.teco_tasks)
        labels = teco_labels(args.thesis_root, results, args.teco_tasks)
    if args.mode in ('preflight', 'zuco'):
        config = json.loads((ROOT / 'configs/zuco1_sources.json').read_text())
        zuco = {r['subject']: args.thesis_root / 'Data/zuco_og_raw' / r['filename']
                for r in config['files'] if r['task'] == 'SR'}
        missing = [str(p) for p in zuco.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f'ZuCo SR native sources missing: {missing}')
        if args.mode == 'preflight' and not (results / 'v4_word_erp_compact/manifest.json').is_file():
            raise FileNotFoundError(f'Historical ZuCo map reference missing: {results}/v4_word_erp_compact')
    if args.mode == 'preflight':
        print(f'INPUTS VERIFIED: {len(readers)} TeCo readers × {len(files)} tasks; {len(zuco)} ZuCo SR readers')
        print('Task 1 uses the original word-label rules. Tasks 2/3 use revised local/contextual agreement.')
        if shutil.disk_usage(out if out.exists() else args.thesis_root).free < BUDGET:
            raise OSError('Need 600 MB free on the output Drive for checkpoints and figures')
        return

    code = digest([VERSION, *[file_digest(path) for path in (
        Path(__file__), ROOT / 'src/word_sentiment_eeg/gaze.py', ROOT / 'src/word_sentiment_eeg/gaze_sources.py')]])
    config = (dict(tasks=list(args.teco_tasks), readers=list(readers), code=code) if args.mode == 'teco'
              else dict(readers=list(zuco), code=code))
    marker = out / f'{args.mode}_completed.json'
    marker.unlink(missing_ok=True)
    proofs = {}
    if args.mode == 'teco':
        frame = montage('teco')
        for reader in readers:
            folder = out / 'checkpoints' / 'teco' / reader
            fit_targets = [folder / f'{task}_fit.npz' for task in args.teco_tasks]
            fit_signatures = [fit_recording(files[task][reader], task, reader, target, code)
                              for task, target in zip(args.teco_tasks, fit_targets)]
            full, held = fit_reader(fit_targets)
            atomic_npz(folder / 'gaze_coefficients_gazecorrected.npz', full=full, heldout=held,
                       channels=frame.labels.to_numpy(str), predictors=np.array(['x', 'y']))
            for task in args.teco_tasks:
                path = folder / f'{task}_audit.npz'
                analyze_recording(files[task][reader], 'teco', task, reader, frame, labels[task],
                                  full, held, path, fit_signatures, code)
                proofs[str(path.relative_to(out))] = file_digest(path)
    else:
        frame = montage('zuco')
        for reader, source in sorted(zuco.items()):
            path = out / 'checkpoints' / 'zuco' / reader / 'SR_audit.npz'
            analyze_recording(source, 'zuco', 'SR', reader, frame, (None, None),
                              None, None, path, [], code)
            proofs[str(path.relative_to(out))] = file_digest(path)
    write_json(marker, {'config': config, 'files': proofs, 'status': 'completed'})
    print(f'COMPLETED {args.mode}: {len(proofs)} verified recording audits', flush=True)


if __name__ == '__main__':
    main()
