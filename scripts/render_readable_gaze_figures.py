"""Redraw the gaze-correction overview from completed audit checkpoints."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from compare_task1_scalp_maps import WINDOW, comparison, topography
from render_gaze_corrected import audited_records, completed, optional_traces, plt, teco_saved
from plot_saved_erps import load_saved
from scan_task1_scalp_maps import analyze
from teco_gaze_correction import montage
from word_sentiment_eeg.teco import NATIVE_HZ


def limits(values):
    maximum = float(np.max(np.abs(values)))
    if not np.isfinite(maximum):
        raise ValueError('Nonfinite voltage reached the figure')
    if maximum == 0:
        return 1.
    ticks = MaxNLocator(nbins=4, symmetric=True).tick_values(-maximum, maximum)
    return float(ticks[-1])


def save(fig, folder, name):
    path = folder / f'{name}.png'
    fig.savefig(path, dpi=170, facecolor='white')
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def scalp_figure(panels, row_labels, folder, name, *, heading, subtitle, correction):
    fig = plt.figure(figsize=(11, 8.9), facecolor='white')
    grids = [fig.add_gridspec(1, 3, left=.08, right=.92, top=top, bottom=bottom, wspace=.17)
             for top, bottom in ((.814, .560), (.448, .194))]
    fig.text(.5, .955, heading, ha='center', fontsize=21, weight='bold')
    fig.text(.5, .915, subtitle, ha='center', fontsize=11, color='#374151')
    for col, label in enumerate(('Positive words', 'Negative words', 'Positive − negative')):
        span = grids[0][0, col].get_position(fig)
        fig.text((span.x0 + span.x1) / 2, .865, label, ha='center', fontsize=12, weight='bold')
    for index, (panel, label, grid) in enumerate(zip(panels, row_labels, grids, strict=True)):
        table, _, sensors, maps = panel
        fig.text(.5, (.830, .464)[index], label, ha='center', color='#24415b',
                 fontsize=14, weight='bold')
        class_limit, contrast_limit = limits(maps[:2]), limits(maps[2])
        axes = [fig.add_subplot(grid[0, col]) for col in range(3)]
        images = [topography(ax, values, sensors, limit, '')
                  for ax, values, limit in zip(axes, maps, (class_limit, class_limit, contrast_limit), strict=True)]
        sensor_tests = table.query("kind == 'electrode'")
        raw = sensor_tests.p_uncorrected.lt(.05).to_numpy()
        adjusted = sensor_tests.p_max_t.lt(.05).to_numpy()
        axes[-1].scatter(*sensors[raw & ~adjusted].T, s=36, facecolors='none',
                         edgecolors='#111827', linewidths=1.2, zorder=5)
        axes[-1].scatter(*sensors[adjusted].T, s=43, facecolors='#111827',
                         edgecolors='white', linewidths=.9, zorder=6)
        axes[-1].text(.5, -.035, f'{raw.sum()} at raw p < .05  ·  {adjusted.sum()} after max-|t|',
                      ha='center', va='top', fontsize=9, transform=axes[-1].transAxes)
        for columns, im, limit, units in ((slice(0, 2), images[0], class_limit, 'Class maps'),
                                          (2, images[-1], contrast_limit, 'Difference map')):
            span = grid[0, columns].get_position(fig)
            bar_axis = fig.add_axes([span.x0, (.525, .159)[index], span.width, .013])
            bar = fig.colorbar(im, cax=bar_axis, orientation='horizontal',
                               ticks=(-limit, 0, limit), format='%.3g')
            bar.ax.tick_params(labelsize=9, length=3)
            bar.set_label(f'{units} (µV)', fontsize=9, labelpad=1)
    legend = [Line2D([], [], marker='o', linestyle='none', markerfacecolor='none',
                     markeredgecolor='#111827', label='Raw p < .05 only'),
              Line2D([], [], marker='o', linestyle='none', markerfacecolor='#111827',
                     markeredgecolor='#111827', label='Max-|t| adjusted p < .05')]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .06), ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .037, correction, ha='center', fontsize=9, color='#374151')
    save(fig, folder, name)


def frontal_figure(values, task, folder):
    times = np.arange(-int(.2 * NATIVE_HZ), int(.8 * NATIVE_HZ) + 1) * 1000 / NATIVE_HZ
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    fig.subplots_adjust(left=.10, right=.97, top=.69, bottom=.24, wspace=.37)
    fig.suptitle(f'TeCo Task {task[-1]} · Frontal EEG around fixation', y=.95, fontsize=19, weight='bold')
    fig.text(.5, .865, f'Same accepted fixations · {len(values)} readers · separate y-axis scales',
             ha='center', fontsize=11, color='#374151')
    colors = ('#a13f37', '#285886')
    for ax, header, signal in zip(axes, ('Before gaze correction', 'After gaze correction'), np.mean(values, axis=0), strict=True):
        ax.axhline(0, color='#cbd5e1', lw=.8)
        ax.axvline(0, color='#64748b', lw=.9, ls='--')
        for wave, color in zip(signal, colors, strict=True):
            ax.plot(times, wave, color=color, lw=1.8)
        bound = limits(signal)
        ax.set(ylim=(-bound, bound), yticks=(-bound, 0, bound), xlim=(-200, 800),
               title=header, ylabel='Voltage (assumed µV)', xlabel='Time from first fixation (ms)')
        ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], color=color, lw=2, label=label)
               for color, label in zip(colors, ('Left frontal', 'Right frontal'), strict=True)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .083), ncol=2, frameon=False)
    fig.text(.5, .055, 'After: gaze model evaluated on held-out sentences. Dashed line: fixation onset.',
             ha='center', fontsize=9, color='#374151')
    save(fig, folder, f'{task}_frontal_before_after')


def render(results, source):
    teco_run = completed(source, 'teco')
    zuco_run = completed(source, 'zuco', optional=True)
    tasks, readers = (teco_run['config'][key] for key in ('tasks', 'readers'))
    folder = source / 'figures_readable'
    folder.mkdir(exist_ok=True)
    _, _, waves, records, _ = audited_records(source, tasks, readers, teco_run, zuco_run)
    frame = montage('teco')
    before, after = [teco_saved(records, frame, index) for index in (0, 1)]
    for task in tasks:
        print(f'Rendering TeCo {task} from saved reader averages', flush=True)
        if task in waves:
            frontal_figure(waves[task], task, folder)
        if len(optional_traces(after, task)) < 5:
            print(f'Skipping {task} scalp maps: fewer than five paired class readers', flush=True)
            continue
        panels = [comparison(saved, task, stage) for saved, stage in
                  ((before, 'Before gaze correction'), (after, 'After gaze correction'))]
        n = int(panels[0][0].readers.iloc[0])
        scalp_figure(
            panels, ('Before gaze correction', 'After gaze correction'), folder,
            f'{task}_scalp_before_after', heading=f'TeCo Task {task[-1]} · Sentiment scalp maps',
            subtitle=f'{WINDOW[0]}–{WINDOW[1]} ms after first fixation · Same epochs and {n} readers',
            correction='Read each color bar separately. TeCo units are assumed µV. Max-|t| covers electrodes and six regions.',
        )
    if zuco_run is not None and 'task1' in tasks and len(optional_traces(after, 'task1')) >= 5:
        zuco = load_saved(results / 'v4_word_erp_compact', 'zuco')
        print('Rendering the shared and selected windows for ZuCo SR and TeCo Task 1', flush=True)
        scans = [analyze(saved, task, label) for saved, task, label in
                 ((zuco, 'SR', 'ZuCo SR'), (after, 'task1', 'TeCo Task 1'))]
        for index, kind in enumerate(('shared', 'selected')):
            panels = [scan[2][index] for scan in scans]
            windows = [WINDOW if index == 0 else scan[3] for scan in scans]
            labels = [f'{label} · {start}–{stop} ms'
                      for label, (start, stop) in zip(('ZuCo SR', 'TeCo Task 1 (gaze corrected)'), windows, strict=True)]
            scalp_figure(
                panels, labels, folder, f'zuco_teco_{kind}_windows',
                heading='ZuCo and TeCo · ' + ('Shared time window' if index == 0 else 'Strongest window in each dataset'),
                subtitle='Voltage after fixation onset · each row has its own voltage scale',
                correction='TeCo units are assumed µV. Max-|t| covers scanned windows and electrodes within each dataset.',
            )
    print(f'READABLE FIGURES COMPLETE: {folder}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thesis-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path)
    args = parser.parse_args()
    results_root = args.thesis_root / 'Results/word_sentiment_eeg'
    render(results_root, args.audit_root or results_root / 'teco_eye_correction')
