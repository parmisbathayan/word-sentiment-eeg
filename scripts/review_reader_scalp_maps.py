"""Measure reader consistency and compare scalp pattern shape at fixed scale."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_task1_scalp_maps import SOURCES, WINDOW, load_saved, plot_coordinates, reader_traces, window_voltage
from reader_and_pooled_scalp_maps import interpolated_grids, pooled_figure, reader_maps

PRE = (-180, -100)
CLASSES = ('positive', 'negative', 'difference')


def normalized(volts):
    centered = volts - volts.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True))
    return np.divide(centered, rms, out=np.full_like(centered, np.nan), where=rms > 0)


def reader_similarity(maps):
    rest = (maps.sum(axis=0) - maps) / (len(maps) - 1)
    return (normalized(maps) * normalized(rest)).mean(axis=-1)


def summarize(name, coords, post, pre):
    anterior = coords[:, 1] >= .50
    left = anterior & (coords[:, 0] <= -.10)
    right = anterior & (coords[:, 0] >= .10)
    if min(left.sum(), right.sum()) < 2:
        raise ValueError(f'Insufficient frontal sites for {name}')
    result = []
    for window_name, maps in [('pre', pre), ('post', post)]:
        asymmetry = maps[..., left].mean(axis=-1) - maps[..., right].mean(axis=-1)
        similarity = reader_similarity(maps)
        for i, kind in enumerate(CLASSES):
            result.append(dict(dataset=name, window=window_name, map=kind, readers=len(maps),
                readers_left_higher=int((asymmetry[:, i] > 0).sum()),
                mean_left_minus_right_uV=asymmetry[:, i].mean(),
                median_reader_to_rest_r=np.nanmedian(similarity[:, i]),
                readers_positive_r=int((similarity[:, i] > 0).sum())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = args.results_root / 'reader_and_pooled_scalp_maps_30hz'
    output.mkdir(exist_ok=True)
    summary, profiles = [], []
    for dataset, task, name, directory in SOURCES:
        saved = load_saved(args.results_root / directory, dataset)
        _, _, traces = reader_traces(saved, task)
        coords = plot_coordinates(saved)
        post = reader_maps(window_voltage(traces, saved.times, WINDOW))
        pre = reader_maps(window_voltage(traces, saved.times, PRE))
        summary.extend(summarize(name, coords, post, pre))
        profiles.append((coords, post))
    x, y, support, grids = interpolated_grids(profiles)
    values = grids[:, 2, support]
    similarity = (normalized(values)[0] * normalized(values)[1]).mean()
    shapes = np.full((3, *support.shape), np.nan)
    shapes[:2, support] = normalized(values)
    shapes[2, support] = shapes[:2, support].mean(axis=0)
    rms = np.std(values, axis=1)
    pd.DataFrame(summary).to_csv(output / 'reader_map_diagnostics.csv', index=False)
    pd.DataFrame([dict(zuco_contrast_rms_uV=rms[0], teco_contrast_rms_assumed_uV=rms[1],
                       spatial_r=similarity)]).to_csv(output / 'cross_dataset_pattern_diagnostics.csv', index=False)
    pooled_figure(plt, x, y, shapes, output / 'normalized_contrast_maps.png',
                  titles=('ZuCo SR', 'TeCo task 1', 'Equal mean of shapes'),
                  unit='Spatially standardized contrast (unitless)',
                  heading=f'Positive − negative · 224–304 ms · cross-dataset spatial r = {similarity:.2f}')
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(f'Contrast RMS: ZuCo {rms[0]:.4f} µV, TeCo {rms[1]:.4f} assumed µV. Spatial r = {similarity:.4f}.')
    print(f'Saved scalp-map diagnostics: {output}', flush=True)


if __name__ == '__main__':
    main()
