"""Compare native-electrode maps from the historical compact first-fixation runs."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from plot_saved_erps import REGIONS, load_saved, write_json
from render_zuco_paper_figures import topography
from word_sentiment_eeg.paper_figure_stats import scalp_geometry

WINDOW = (224, 304)
SOURCES = (
    ('zuco', 'SR', 'ZuCo SR', 'v4_word_erp_compact'),
    ('teco', 'task1', 'TeCo task 1', 'teco_v1_word_erp_compact'),
)


def sign_flip_tests(differences):
    """Exact two-sided reader sign flips, with max-|t| across sites."""
    n = len(differences)
    if not 5 <= n <= 12 or not np.isfinite(differences).all():
        raise ValueError('Expected finite paired differences for 5–12 readers')
    signed = np.asarray(list(product((1, -1), repeat=n)), dtype=float) @ differences
    squares = np.sum(differences ** 2, axis=0)
    variance = np.maximum((squares - signed ** 2 / n) / (n - 1), 0)
    total = np.abs(signed / n)
    se = np.sqrt(variance / n)
    stats = np.divide(total, se, out=np.zeros_like(total), where=se > 0)
    stats[(se == 0) & (total > 0)] = np.inf
    observed = stats[0] * np.sign(differences.mean(axis=0))
    threshold = np.nextafter(stats[0], -np.inf)
    return observed, (stats >= threshold).mean(axis=0), (stats.max(axis=1)[:, None] >= threshold).mean(axis=0)


def reader_traces(saved, task):
    classes = [saved.groups.index(label) for label in ('positive', 'negative')]
    readers = [r for r in saved.records if r.task == task and np.all(r.counts[classes] >= 5)]
    return classes, readers, np.stack([r.means[classes] for r in readers])


def window_voltage(traces, times, window):
    # Integrate on native timestamps, interpolating only the common endpoints.
    start, stop = window
    inner = (times > start) & (times < stop)
    grid = np.r_[start, times[inner], stop]
    boundaries = np.apply_along_axis(lambda wave: np.interp(window, times, wave), -1, traces)
    waves = np.concatenate((boundaries[..., :1], traces[..., inner], boundaries[..., 1:]), axis=-1)
    return np.sum((waves[..., 1:] + waves[..., :-1]) * np.diff(grid) / 2, axis=-1) / (stop - start)


def plot_coordinates(saved):
    montage = saved.montage
    if saved.dataset == 'teco':
        montage = montage.assign(X=montage.Y, Y=-montage.X)
    xy, _ = scalp_geometry(montage)
    return xy


def comparison(saved, task, name):
    classes, readers, traces = reader_traces(saved, task)
    means = window_voltage(traces, saved.times, WINDOW)
    contrast = means[:, 0] - means[:, 1]
    montage = saved.montage
    regions = montage.region.to_numpy()
    if set(regions) != set(REGIONS):
        raise ValueError('Unexpected scalp regions')
    region_values = np.column_stack([contrast[:, regions == r].mean(axis=1) for r in REGIONS])
    tests = np.column_stack((contrast, region_values))
    stats, raw, adjusted = sign_flip_tests(tests)
    positives, negatives = means.mean(axis=0)
    n = len(saved.channels)
    results = pd.DataFrame(dict(dataset=name, kind=['electrode'] * n + ['region'] * len(REGIONS),
                                site=[*saved.channels, *REGIONS], region=[*regions, *REGIONS],
                                readers=len(readers), difference_uV=tests.mean(axis=0),
                                t=stats, p_uncorrected=raw, p_max_t=adjusted))
    counts = pd.DataFrame([dict(dataset=name, reader=r.subject, positive=int(r.counts[classes[0]]),
                                negative=int(r.counts[classes[1]])) for r in readers])
    return results, counts, plot_coordinates(saved), (positives, negatives, contrast.mean(axis=0))


def render(panels, output, *, row_windows=None, limits=None,
           filename='matched_scalp_maps_dataset_scales', title=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5), layout='constrained')
    for index, (axes_row, (results, _, xy, maps)) in enumerate(zip(axes, panels)):
        name = results.dataset.iloc[0]
        limit = limits[index] if limits is not None else (np.abs(maps).max() or 1.0)
        if row_windows is not None:
            start, stop = row_windows[index]
            name = f'{name} · {start}–{stop} ms'
        for ax, values, title in zip(axes_row, maps, ('Positive', 'Negative', 'Positive − negative')):
            im = topography(ax, values, xy, limit, f'{name} · {title}')
        sensors = results.query("kind == 'electrode'")
        uncorrected = sensors.p_uncorrected.lt(.05).to_numpy()
        corrected = sensors.p_max_t.lt(.05).to_numpy()
        axes_row[-1].scatter(*xy[uncorrected & ~corrected].T, s=26, facecolors='none', edgecolors='black')
        axes_row[-1].scatter(*xy[corrected].T, s=39, facecolors='black', edgecolors='white')
        axes_row[-1].text(0, -1.10, f'{uncorrected.sum()} uncorrected · {corrected.sum()} corrected',
                          ha='center', va='top', fontsize=9)
        unit = 'Assumed µV' if name.startswith('TeCo') else 'µV'
        fig.colorbar(im, ax=axes_row.tolist(), shrink=.72, label=f'{name} voltage ({unit})')
    fig.suptitle((title or 'Word-fixation scalp maps · 224–304 ms · one scale per dataset')
                 + '\nOpen: uncorrected p < .05 only · Filled: max-|t| p < .05')
    fig.savefig(output / (filename + '.png'), dpi=180)
    fig.savefig(output / (filename + '.svg'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--plot-only', action='store_true',
                        help='Redraw with dataset-specific scales and preserve the original result tables')
    args = parser.parse_args()
    root = args.results_root
    output = root / 'matched_scalp_maps_30hz'
    panels, provenance = [], {}
    for dataset, task, name, directory in SOURCES:
        print(f'Verifying saved class averages for {name}…', flush=True)
        saved = load_saved(root / directory, dataset)
        panels.append(comparison(saved, task, name))
        provenance[name] = dict(source=directory, units=saved.units, hashes=saved.hashes)
    output.mkdir(exist_ok=True)
    tests = pd.concat([panel[0] for panel in panels], ignore_index=True)
    if args.plot_only:
        original = pd.read_csv(output / 'electrode_and_region_tests.csv')
        pd.testing.assert_frame_equal(tests, original, check_exact=False, rtol=1e-10, atol=1e-12)
        render(panels, output)
        print(f'Saved revised figure with separate dataset scales in {output}', flush=True)
        return
    tests.to_csv(output / 'electrode_and_region_tests.csv', index=False)
    pd.concat([panel[1] for panel in panels], ignore_index=True).to_csv(output / 'reader_counts.csv', index=False)
    render(panels, output)
    write_json(output / 'protocol.json', dict(window_ms=WINDOW, sources=provenance,
        analysis='Descriptive 30 Hz first-fixation averages, equal reader weights, baseline as saved',
        correction='Exact paired reader sign flips, max |t| over the electrodes and six regional means within each dataset',
        interpretation='Separate within-dataset contrasts. Native montages and cohort selection differ. No regression cleaning or covariate matching.'))
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
