"""Paths, saved inputs and result files shared by the four follow-up notebooks."""
import contextlib
import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path('Results/word_sentiment_eeg')
OUTPUT = BASE / 'professor_followup_v1'
TASK1 = {'teco': 'task1', 'zuco': 'SR'}
SEEDS = 10


def output_folder(thesis, name):
    folder = Path(thesis) / OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def add_repo(repo):
    """Make the pinned checkout importable."""
    for part in ('scripts', 'src'):
        path = str(Path(repo) / part)
        if path not in sys.path:
            sys.path.insert(0, path)


def classification_inputs(thesis):
    """Trial table and arrays from the averaging experiments (read only if they already exist)."""
    import sentiment_averaging_inputs as inputs
    saved = Path(thesis) / BASE / 'sentiment_averaging_experiments_v1'
    if (saved / 'inputs/complete.json').is_file():
        print('Using the inputs saved by the averaging experiments', flush=True)
        return inputs.load_inputs(Path(thesis), saved)
    print('Saved averaging inputs not found, preparing them again', flush=True)
    return inputs.load_inputs(Path(thesis), output_folder(thesis, 'inputs_rebuilt'), initialize=True)


def study(meta, data, dataset, target):
    from sentiment_averaging_inputs import Study
    return Study.from_cache(meta, data, dataset, TASK1[dataset], target, '')


def rsa_inputs(thesis):
    """Task 1 trials of both languages exactly as in the first RSA run: 48 post and 12 pre-onset values."""
    import cross_dataset_rsa as rsa
    return rsa.load_cached(Path(thesis))


def two_sided(observed, null):
    """Share of shuffles at least as far from the middle of the shuffles, in either direction."""
    null = np.asarray(null, float)
    upper = (1 + np.sum(null >= observed - 1e-12)) / (len(null) + 1)
    lower = (1 + np.sum(null <= observed + 1e-12)) / (len(null) + 1)
    return float(min(1, 2 * min(upper, lower)))


def fdr(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1)
    return out


def save(folder, name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    temp = folder / (name + '.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(folder / name)
    print('Saved', folder / name, len(frame), 'rows', flush=True)
    return frame


def finish(folder, number, notes):
    """Small zip with only the result tables, for filling the slides."""
    (folder / 'notes.json').write_text(json.dumps(notes, indent=2, default=str))
    target = folder / f'followup_{number}_results.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.glob('*.csv')) + [folder / 'notes.json']:
            z.write(path, path.name)
    print('Results zip:', target, flush=True)
    return target


def quick(module, thesis, constants=None, keep_folder=False, **small):
    """Run the whole notebook once with tiny settings, so that an error shows up in the first minutes.

    The scores mean nothing. They go to a temporary folder, except with keep_folder, where the real folder
    is used because its slow first part can be reused.
    """
    start, log = time.time(), io.StringIO()
    changed = dict(constants or {})
    if not keep_folder:
        scratch = Path('/tmp/followup_quick') / module.NAME
        shutil.rmtree(scratch, ignore_errors=True)
        changed['NAME'] = str(scratch)
    before = {name: getattr(module, name) for name in changed}
    print('Quick check with tiny settings', flush=True)
    try:
        for name, value in changed.items():
            setattr(module, name, value)
        with contextlib.nullcontext() if keep_folder else contextlib.redirect_stdout(log):
            module.run(thesis, **small)
    except BaseException:
        print(log.getvalue()[-3000:])
        raise
    finally:
        for name, value in before.items():
            setattr(module, name, value)
    print(f'Quick check passed in {(time.time() - start) / 60:.1f} min. The full run is the next cell.', flush=True)
