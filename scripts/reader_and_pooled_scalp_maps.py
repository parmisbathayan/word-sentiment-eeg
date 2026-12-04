"""Reader-level and equal-dataset scalp maps at the shared reference window."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_task1_scalp_maps import (
    SOURCES, WINDOW, load_saved, plot_coordinates, reader_traces, topography,
    window_voltage, write_json,
)

TITLES = ('Positive', 'Negative', 'Positive − negative')


def reader_maps(volts):
    return np.stack((volts[:, 0], volts[:, 1], volts[:, 0] - volts[:, 1]), axis=1)


def interpolated_grids(profiles, resolution=151):
    """Average the two dataset maps only where both native layouts have support."""
    from scipy.interpolate import LinearNDInterpolator

    axis = np.linspace(-1, 1, resolution)
    x, y = np.meshgrid(axis, axis)
    grids = np.asarray([
        LinearNDInterpolator(xy, values.mean(axis=0).T)(x, y).transpose(2, 0, 1)
        for xy, values in profiles
    ])
    support = (x * x + y * y <= 1) & np.isfinite(grids).all(axis=(0, 1))
    if not support.any():
        raise ValueError('The two electrode layouts have no common grid support')
    return x, y, support, grids


def common_grid(profiles, resolution=151):
    x, y, support, grids = interpolated_grids(profiles, resolution)
    pooled = np.full(grids.shape[1:], np.nan)
    pooled[:, support] = grids[:, :, support].mean(axis=0)
    return x, y, support, pooled


def reader_figure(plt, name, readers, coords, values, output):
    fig, axes = plt.subplots(len(readers), 3, figsize=(8, 2.12 * len(readers)), layout='constrained')
    limit = np.abs(values).max() or 1.0
    for i, (reader, row, maps) in enumerate(zip(readers, axes, values)):
        for j, (ax, point_values) in enumerate(zip(row, maps)):
            im = topography(ax, point_values, coords, limit, TITLES[j] if i == 0 else '')
        row[0].text(-1.07, 0, reader.subject, va='center', ha='right', fontsize=9)
    unit = 'assumed µV' if name.startswith('TeCo') else 'µV'
    fig.colorbar(im, ax=axes, shrink=.64, label=f'Voltage ({unit})')
    fig.suptitle(f'{name} · individual reader scalp maps · {WINDOW[0]}–{WINDOW[1]} ms')
    fig.savefig(output, dpi=160)
    plt.close(fig)


def pooled_figure(plt, x, y, maps, output, *, titles=TITLES,
                  unit='Voltage (TeCo units assumed µV)', heading=None):
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout='constrained')
    limit = np.nanmax(np.abs(maps)) or 1.0
    for ax, values, title in zip(axes, maps, titles):
        im = ax.imshow(values, extent=(x.min(), x.max(), y.min(), y.max()), origin='lower',
                       cmap='RdYlBu_r', vmin=-limit, vmax=limit)
        ax.add_patch(Circle((0, 0), 1, fill=False, lw=.7, color='black'))
        ax.plot([-.08, 0, .08], [1, 1.13, 1], color='black', lw=.7)
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.15), title=title)
        ax.axis('off')
    fig.colorbar(im, ax=axes, shrink=.76, label=unit)
    fig.suptitle(heading or 'ZuCo SR + TeCo task 1 · equal dataset weights · 224–304 ms\n'
                 'Common scalp-grid coverage · descriptive average')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = args.results_root / 'reader_and_pooled_scalp_maps_30hz'
    output.mkdir(exist_ok=True)
    profiles, sources, rows = [], {}, []
    for dataset, task, name, directory in SOURCES:
        print(f'{name}: verifying saved averages and making reader maps', flush=True)
        saved = load_saved(args.results_root / directory, dataset)
        classes, readers, traces = reader_traces(saved, task)
        if not readers or len({r.subject for r in readers}) != len(readers):
            raise ValueError(f'Unexpected reader roster for {name}')
        values = reader_maps(window_voltage(traces, saved.times, WINDOW))
        coords = plot_coordinates(saved)
        reader_figure(plt, name, readers, coords, values, output / f'{dataset}_reader_maps.png')
        profiles.append((coords, values))
        sources[name] = dict(directory=directory, readers=len(readers), hashes=saved.hashes)
        rows.extend(dict(dataset=name, reader=r.subject, positive_trials=int(r.counts[classes[0]]),
                         negative_trials=int(r.counts[classes[1]])) for r in readers)
    x, y, support, pooled = common_grid(profiles)
    np.savez_compressed(output / 'pooled_grid.npz', x=x, y=y, common_support=support,
                        maps_uV=pooled, maps=np.asarray(TITLES))
    pooled_figure(plt, x, y, pooled, output / 'equal_dataset_maps.png')
    pd.DataFrame(rows).to_csv(output / 'reader_counts.csv', index=False)
    write_json(output / 'protocol.json', dict(window_ms=WINDOW, sources=sources,
        pooling='Equal reader weights within dataset. Linear interpolation to common scalp grid. Equal dataset weights in overlap only.',
        scope='Descriptive; TeCo native units assumed µV. No pooled significance test.'))
    print(f'Saved reader maps and equal-dataset maps: {output}', flush=True)


if __name__ == '__main__':
    main()
