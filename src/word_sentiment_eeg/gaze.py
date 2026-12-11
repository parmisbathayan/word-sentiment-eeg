"""Align fixation eye tracking to sentence EEG and fit within-sentence gaze slopes."""
from dataclasses import dataclass

import numpy as np

from .erp import locate


@dataclass
class AlignedGaze:
    start: int
    xy: np.ndarray
    measured: np.ndarray
    anchors: int
    inliers: int
    error_ms: float
    clock: str

    @property
    def stop(self):
        return self.start + len(self.xy)

    @property
    def centered(self):
        return self.xy - self.xy.mean(axis=0)


def gaze_matrix(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim != 2 or array.dtype.kind not in 'fiu':
        return None
    if array.shape[1] not in range(3, 9) and array.shape[0] in range(3, 9):
        array = array.T
    if array.shape[1] not in range(3, 9) or len(array) < 3:
        return None
    values = array[:, :3].astype(float)
    if not np.isfinite(values[0, 0]) or not np.all(np.diff(values[:, 0]) > 0):
        return None
    return values


def align(raw, words, hz, clocks=('ms',)):
    """Return the covered gaze span and the exact first EEG fixation per word.

    Each word carries paired lists of EEG/ET slots. Unpaired lists cannot be
    aligned safely, but the first EEG slot can still be located for diagnostics.
    """
    offsets, traces, firsts = [], [], []
    for eegs, ets in words:
        paired = len(eegs) == len(ets)
        firsts.append(None)
        for index, eeg in enumerate(eegs):
            gaze = gaze_matrix(ets[index]) if paired else None
            if eeg is None or (index > 0 and gaze is None):
                continue
            onset, _ = locate(raw, eeg)
            if index == 0:
                firsts[-1] = onset
            if onset is not None and gaze is not None:
                offsets.append((gaze[0, 0], onset))
                traces.append(gaze)
    if len(offsets) < 3:
        return None, firsts

    stamps, onsets = np.asarray(offsets).T
    units = {'ms': hz / 1e3, 's': hz, 'us': hz / 1e6}
    best = None
    for clock in clocks:
        scale = units[clock]
        estimates = onsets - stamps * scale
        offset = np.median(estimates)
        distances = np.abs(estimates - offset) / hz * 1e3
        good = distances <= 10
        if good.sum() < 3 or good.mean() < .6 or np.ptp(onsets[good]) < hz / 4:
            continue
        score = (int(good.sum()), -float(np.median(distances[good])))
        if best is None or score > best[0]:
            best = (score, clock, scale, good, np.median(estimates[good]))
    if best is None:
        return None, firsts
    score, clock, scale, good, offset = best

    gaze = np.concatenate([trace for trace, keep in zip(traces, good) if keep])
    samples = gaze[:, 0] * scale + offset
    valid = np.isfinite(gaze[:, 1:]).all(axis=1) & (samples >= 0) & (samples <= raw.shape[1] - 1)
    # EyeLink represents missing gaze with a large negative placeholder.
    valid &= (np.abs(gaze[:, 1:]) < 1e6).all(axis=1)
    samples, gaze = samples[valid], gaze[valid, 1:]
    if len(samples) < 3:
        return None, firsts
    unique, inv, counts = np.unique(samples, return_inverse=True, return_counts=True)
    values = [np.bincount(inv, weights=gaze[:, axis]) / counts for axis in range(2)]
    start, last = int(np.ceil(unique[0])), int(np.floor(unique[-1]))
    if last - start < hz / 4:
        return None, firsts
    grid = np.arange(start, last + 1)
    measured = np.unique(np.rint(unique).astype(int))
    measured = measured[(measured >= start) & (measured <= last)]
    xy = np.column_stack([np.interp(grid, unique, axis) for axis in values])
    error = np.median(np.abs(onsets[good] - (stamps[good] * scale + offset))) / hz * 1e3
    return AlignedGaze(start, xy, measured, len(offsets), score[0], float(error), clock), firsts


def sufficient_statistics(raw, gaze):
    x = gaze.centered
    # The centered predictors are orthogonal to the per-sentence intercept.
    return x.T @ x, x.T @ raw[:, gaze.start:gaze.stop].T


def coefficients(xx, xy):
    if np.linalg.matrix_rank(xx) != 2 or not np.isfinite(xy).all():
        raise ValueError('Gaze x and y do not independently vary in the fitted recording set')
    return np.linalg.solve(xx, xy)

