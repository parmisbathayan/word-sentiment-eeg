"""Scan 80 ms post-fixation windows and correct across windows and electrodes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from compare_task1_scalp_maps import (
    SOURCES, WINDOW, load_saved, plot_coordinates, reader_traces, render,
    window_voltage, write_json,
)

WIDTH, STEP, END = 80, 20, 800
WINDOWS = sorted({(start, start + WIDTH) for start in range(0, END - WIDTH + 1, STEP)} | {WINDOW})


def scan_max_t(differences):
    """Input [window, reader, electrode]. Reuse each reader flip everywhere."""
    if differences.ndim != 3 or not np.isfinite(differences).all():
        raise ValueError('Expected finite window × reader × electrode differences')
    n = differences.shape[1]
    if not 5 <= n <= 12:
        raise ValueError('Expected 5–12 paired readers')
    signs = np.asarray(list(product((1, -1), repeat=n)), dtype=float)
    null_max = np.zeros(len(signs))
    thresholds, observed, raw = [], [], []
    for contrast in differences:
        total = np.einsum("sr,re->se", signs, contrast, optimize=False)
        # The two globally opposite assignments must match despite roundoff.
        total = (total - total[::-1]) / 2
        squares = np.sum(contrast ** 2, axis=0)
        variance = np.maximum((squares - total ** 2 / n) / (n - 1), 0)
        se = np.sqrt(variance / n)
        absolute_mean = np.abs(total / n)
        stats = np.divide(absolute_mean, se, out=np.zeros_like(se), where=se > 0)
        stats[(se == 0) & (absolute_mean > 0)] = np.inf
        threshold = np.nextafter(stats[0], -np.inf)
        thresholds.append(threshold)
        observed.append(stats[0] * np.sign(total[0]))
        raw.append((stats >= threshold).mean(axis=0))
        np.maximum(null_max, stats.max(axis=1), out=null_max)
    corrected = [(null_max[:, None] >= threshold).mean(axis=0) for threshold in thresholds]
    return np.asarray(observed), np.asarray(raw), np.asarray(corrected)


def analyze(saved, task, name):
    _, readers, traces = reader_traces(saved, task)
    volts = np.stack([window_voltage(traces, saved.times, window) for window in WINDOWS])
    contrasts = volts[:, :, 0] - volts[:, :, 1]
    stats, raw, corrected = scan_max_t(contrasts)
    pos, neg = volts.mean(axis=1).transpose(1, 0, 2)
    maps = np.stack((pos, neg, contrasts.mean(axis=1)), axis=1)
    windows, tables = [], []
    for i, (start, stop) in enumerate(WINDOWS):
        windows.append(dict(dataset=name, start_ms=start, end_ms=stop, readers=len(readers),
                            uncorrected_electrodes=int((raw[i] < .05).sum()),
                            corrected_electrodes=int((corrected[i] < .05).sum()),
                            peak_abs_t=float(np.abs(stats[i]).max())))
        tables.append(pd.DataFrame(dict(dataset=name, start_ms=start, end_ms=stop, kind='electrode',
                          site=saved.channels, region=saved.montage.region.to_numpy(),
                          difference_uV=maps[i, 2], t=stats[i], p_uncorrected=raw[i], p_max_t=corrected[i])))
    winner = max(range(len(WINDOWS)), key=lambda i: (windows[i]['corrected_electrodes'],
                 windows[i]['uncorrected_electrodes'], windows[i]['peak_abs_t'], -WINDOWS[i][0]))
    for i, row in enumerate(windows):
        row.update(selected=i == winner, shared_reference=WINDOWS[i] == WINDOW)
    xy = plot_coordinates(saved)
    shared = WINDOWS.index(WINDOW)
    panels = [(tables[i], None, xy, maps[i]) for i in (shared, winner)]
    return windows, tables, panels, WINDOWS[winner]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    args = parser.parse_args()
    output = args.results_root / 'matched_scalp_window_scan_80ms'
    summaries, tables, shared, peaks, selected, limits, provenance = [], [], [], [], [], [], {}
    for dataset, task, name, directory in SOURCES:
        print(f'{name}: verifying the saved reader averages and scanning {len(WINDOWS)} windows', flush=True)
        saved = load_saved(args.results_root / directory, dataset)
        windows, site_tables, (ref, peak), peak_window = analyze(saved, task, name)
        summaries.extend(windows)
        tables.extend(site_tables)
        shared.append(ref)
        peaks.append(peak)
        selected.append(peak_window)
        limits.append(max(np.abs(ref[-1]).max(), np.abs(peak[-1]).max()) or 1.0)
        provenance[name] = dict(source=directory, units=saved.units, hashes=saved.hashes)
    output.mkdir(exist_ok=True)
    sites = pd.concat(tables, ignore_index=True)
    sites.to_csv(output / 'all_window_electrodes.csv', index=False)
    sites.loc[sites.p_max_t.lt(.05)].to_csv(output / 'electrodes_surviving_scan.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'window_summary.csv', index=False)
    render(shared, output, row_windows=[WINDOW] * 2, limits=limits, filename='shared_224_304_ms',
           title='Shared reference window · correction across all scanned windows and electrodes')
    render(peaks, output, row_windows=selected, limits=limits, filename='strongest_windows',
           title='Strongest windows by dataset · correction across all scanned windows and electrodes')
    write_json(output / 'protocol.json', dict(windows_ms=WINDOWS, sources=provenance,
        correction='Two-sided max |t| over electrodes and windows within each dataset, using the same exact reader sign flips for the whole scan',
        selection='Most corrected electrodes, then most uncorrected, then largest absolute t, then earliest start. Exploratory if no corrected electrode.',
        shared='224–304 ms included in both correction families; dataset-specific voltage scales are held fixed across the two figures'))
    print(f'Saved completed scalp map window scan: {output}', flush=True)


if __name__ == '__main__':
    main()
