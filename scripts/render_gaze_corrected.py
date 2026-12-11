"""Redraw the legacy FRP and scalp figures from gaze-corrected reader means."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_task1_scalp_maps import WINDOW, comparison, plot_coordinates, reader_traces, render, window_voltage
from plot_saved_erps import Record, Saved, TECO_COMPARISONS, load_saved, plot_collection
from reader_and_pooled_scalp_maps import common_grid, interpolated_grids, pooled_figure, reader_figure, reader_maps
from review_reader_scalp_maps import PRE, normalized, summarize
from scan_task1_scalp_maps import analyze
from teco_gaze_correction import frontal_groups, montage
from word_sentiment_eeg.common import atomic_npz, file_digest, write_json
from word_sentiment_eeg.teco import NATIVE_HZ
from word_sentiment_eeg.teco_erp import GROUPS

SUFFIX = '_gazecorrected'
EPOCH_COVERAGE = ('first_slot_candidates', 'matched_first_slot', 'complete_gaze_covered_epoch',
                  'before_amplitude_pass', 'heldout_amplitude_pass', 'full_amplitude_pass',
                  'paired_labelled_epochs')
SENTENCE_COLUMNS = ('sentence_position', 'fold', 'anchors', 'inliers', 'measured_samples',
                    'alignment_error_ms', 'r_before', 'slope_before_uV_per_100px',
                    'r_after_heldout', 'slope_after_heldout_uV_per_100px', 'r_after_in_sample',
                    'interpolated_grid_samples', 'r_squared_time_before')


def marked(folder, filename):
    name = Path(filename)
    return folder / (name.stem + SUFFIX + name.suffix)


def completed(out, dataset, *, optional=False):
    marker = out / f'{dataset}_completed.json'
    if optional and not marker.is_file():
        return None
    entry = json.loads(marker.read_text())
    if entry.get('status') != 'completed':
        raise ValueError(f'Audit is incomplete: {marker}')
    for relative, sha in entry['files'].items():
        if file_digest(out / relative) != sha:
            raise ValueError(f'Audit checkpoint changed: {relative}')
    return entry


def audited_records(out, tasks, readers, teco_run, zuco_run):
    tables, counts = [], []
    waves, records, examples = {}, [], {}
    sources = [('teco', task, reader) for task in tasks for reader in readers]
    if zuco_run:
        sources += [('zuco', 'SR', reader) for reader in zuco_run['config']['readers']]
    proofs = teco_run['files'] | (zuco_run['files'] if zuco_run else {})
    for dataset, task, reader in sources:
        relative = f'checkpoints/{dataset}/{reader}/{task}_audit.npz'
        if relative not in proofs:
            raise ValueError(f'No completed audit for {dataset}/{task}/{reader}')
        with np.load(out / relative, allow_pickle=False) as a:
            table = pd.DataFrame(a['rows'], columns=SENTENCE_COLUMNS)
            table.insert(0, 'reader', reader)
            table.insert(0, 'task', task)
            table.insert(0, 'dataset', dataset)
            table['clock'] = a['clocks']
            tables.append(table)
            if dataset == 'teco':
                row = dict(zip(EPOCH_COVERAGE, a['epoch_counts'].tolist()))
                labelled, unjoined = a['join_counts']
                counts.append(dict(task=task, reader=reader, words_seen=int(labelled), missing_labels=int(unjoined),
                                   validation_ramp_epochs=int(a['ramp_count']), **row))
                sums, ns = a['sums'], a['count']
                means = np.divide(sums, ns[None, :, None, None], out=np.zeros_like(sums),
                                  where=ns[None, :, None, None] > 0)
                records.append((Record(task, reader, means[0], ns), Record(task, reader, means[1], ns)))
                if a['ramp_count'] > 0:
                    waves.setdefault(task, []).append(a['ramp'] / a['ramp_count'])
            if (dataset, task) not in examples and 'example0' in a:
                examples[(dataset, task)] = (reader, a['example0'])
    audit = pd.concat(tables, ignore_index=True)
    coverage = pd.DataFrame(counts)
    return audit, coverage, waves, records, examples


def render_diagnostics(out, audit, waves, examples):
    audit['r_squared_gaze_before'] = audit.r_before ** 2
    audit['r_squared_gaze_after_heldout'] = audit.r_after_heldout ** 2
    fields = ['r_squared_gaze_before', 'r_squared_gaze_after_heldout', 'r_squared_time_before', 'r_before', 'r_after_heldout', 'r_after_in_sample', 'slope_before_uV_per_100px',
              'slope_after_heldout_uV_per_100px', 'alignment_error_ms']
    groups = audit.groupby(['dataset', 'task', 'reader'], sort=False)
    stats = groups[fields].median()
    stats['sentences_audited'] = groups.size()
    stats['sentences_aligned'] = groups.inliers.apply(lambda s: (s >= 3).sum())
    stats['sentences_with_r'] = groups.r_before.count()
    stats['measured_gaze_samples'] = groups.measured_samples.sum()
    stats['gaze_grid_samples'] = groups.interpolated_grid_samples.sum()
    stats.to_csv(marked(out, 'reader_gaze_diagnostics.csv'))
    for (dataset, task), part in stats.groupby(level=[0, 1], sort=False):
        print(f'{dataset}/{task}: {int(part.sentences_aligned.sum())}/{int(part.sentences_audited.sum())} aligned; '
              f'median reader r before {part.r_before.median():.3f}; held-out after {part.r_after_heldout.median():.3f}', flush=True)
    audit.to_csv(marked(out, 'sentence_gaze_diagnostics.csv'), index=False)

    data = list(stats.groupby(level=[0, 1], sort=False))
    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 4.2), sharey=True, squeeze=False,
                             layout='constrained')
    for ax, ((dataset, task), part) in zip(axes[0], data):
        before, after = part.r_before.to_numpy(), part.r_after_heldout.to_numpy()
        for i, (a, b) in enumerate(zip(before, after)):
            if np.isfinite(b):
                ax.plot([0, 1], [a, b], color='#a7afb8', lw=1)
                ax.scatter(1, b, color='#0d8278', s=18)
            if np.isfinite(a):
                ax.scatter(0, a, color='#9d4240', s=18, zorder=3)
        ax.set(xlim=(-.4, 1.4) if dataset == 'teco' else (-.5, .5), ylim=(-1.03, 1.03), title=f'{dataset.upper()} {task}')
        ax.set_xticks([0, 1] if dataset == 'teco' else [0],
                      ['Before', 'After\n(held-out)'] if dataset == 'teco' else ['As released'])
        ax.axhline(0, color='0.45', lw=.6, linestyle='--')
        if not np.isfinite(before).any():
            ax.text(0, .20, 'No verified gaze alignment', ha='center', fontsize=9)
    axes[0, 0].set_ylabel('Median within-sentence r per reader')
    fig.suptitle('Frontal left − right voltage versus horizontal gaze')
    fig.savefig(marked(out, 'sentence_lateral_vs_gaze.png'), dpi=160)
    plt.close(fig)

    if waves:
        fig, axes = plt.subplots(len(waves), 2, figsize=(11, 2.8 * len(waves)), sharex=True,
                                 squeeze=False, layout='constrained')
        for row, (task, values) in zip(axes, waves.items()):
            values = np.stack(values)
            times = np.arange(-int(.2 * NATIVE_HZ), int(.8 * NATIVE_HZ) + 1) * 1000 / NATIVE_HZ
            for label, ax, signals in zip(('Before', 'After · held-out sentences'), row, values.mean(axis=0)):
                for name, curve, color in zip(('Left frontal lateral', 'Right frontal lateral'),
                                             signals, ('#ab4242', '#27558d')):
                    ax.plot(times, curve, label=name, color=color)
                ax.set_title(f'TeCo {task} · {label} · n={len(values)} readers')
                ax.axvline(0, color='0.4', lw=.6)
                ax.set(xlabel='First fixation onset (ms)', ylabel='Voltage (assumed µV)')
            limit = np.abs(values.mean(axis=0)).max() or 1
            for ax in row:
                ax.set_ylim(-1.08 * limit, 1.08 * limit)
        axes[0, 0].legend(loc='upper left')
        fig.suptitle('Same word-locked epochs before and after gaze regression')
        fig.savefig(marked(out, 'word_locked_lateral_ramps.png'), dpi=160)
        plt.close(fig)

    if examples:
        fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2.65 * len(examples)),
                                 squeeze=False, layout='constrained')
        for ax, ((dataset, task), (reader, trace)) in zip(axes[:, 0], examples.items()):
            t, gaze, before, after = trace
            ax.plot(t, before, color='#ab4242', label='Before')
            if np.isfinite(after).any():
                ax.plot(t, after, color='#0d8278', label='After (held-out)')
            ax.set(xlabel='Time in gaze-covered sentence (s)', ylabel='Left − right (µV)',
                   title=f'{dataset.upper()} {task} · {reader} · first alignable example with >100 px gaze range')
            ax.legend(loc='upper left')
            twin = ax.twinx()
            twin.plot(t, gaze, color='#506c92', alpha=.55)
            twin.set_ylabel('Horizontal gaze (px)', color='#506c92')
        fig.savefig(marked(out, 'example_sentence_traces.png'), dpi=160)
        plt.close(fig)


def teco_saved(records, frame, index):
    hz = NATIVE_HZ
    times = np.arange(-int(.2 * hz), int(.8 * hz) + 1) * 1000 / hz
    return Saved('teco', GROUPS, times, frame.labels.tolist(), frame,
                 [pair[index] for pair in records], TECO_COMPARISONS, {}, 'Assumed µV (native scale)')


def optional_traces(saved, task):
    classes = [saved.groups.index(label) for label in ('positive', 'negative')]
    return [r for r in saved.records if r.task == task and np.all(r.counts[classes] >= 5)]


def render_outputs(out, results, tasks, readers, *, teco_only=False):
    teco_run = completed(out, 'teco')
    if teco_run['config']['tasks'] != list(tasks) or teco_run['config']['readers'] != list(readers):
        raise ValueError('TeCo rendering must use the same tasks and readers as the fitted correction')
    zuco_run = None if teco_only else completed(out, 'zuco')
    plots = out / 'figures'
    plots.mkdir(parents=True, exist_ok=True)
    (plots / 'figures_completed_gazecorrected.json').unlink(missing_ok=True)
    audit, coverage, waves, records, examples = audited_records(out, tasks, readers, teco_run, zuco_run)
    render_diagnostics(plots, audit, waves, examples)
    coverage.to_csv(marked(plots, 'epoch_and_label_coverage.csv'), index=False)
    frame = montage('teco')
    before, teco = [teco_saved(records, frame, i) for i in (0, 1)]
    if len(readers) >= 5:
        plot_collection(plots, 'teco', saved=teco, suffix=SUFFIX)
        from run_teco_erp import summarize as render_compact_frps
        for task in tasks:
            records_for_task = [record for record in teco.records if record.task == task]
            items = [dict(subject=record.subject, counts=dict(zip(GROUPS, record.counts.tolist())))
                     for record in records_for_task]
            render_compact_frps(plots / 'compact_frp' / task, items, frame.rename(columns={'labels': 'channel'}),
                                means={record.subject: record.means for record in records_for_task},
                                suffix=SUFFIX, task=f'{task} · gaze corrected')
    zuco = None if teco_only else load_saved(results / 'v4_word_erp_compact', 'zuco')
    summary, regions, tests, window_rows, site_rows = [], [], [], [], []
    scope = [('teco', teco, task, f'TeCo task {task[-1]} · gaze corrected') for task in tasks]
    if zuco is not None:
        scope.insert(0, ('zuco', zuco, 'SR', 'ZuCo SR'))
    panels, scans = {}, {}
    for dataset, saved, task, name in scope:
        roster = optional_traces(saved, task)
        if len(roster) < 5:
            regions.append(dict(dataset=name, readers=len(roster), status='Fewer than five paired class readers'))
            continue
        _, roster, traces = reader_traces(saved, task)
        coords = plot_coordinates(saved)
        maps = reader_maps(window_voltage(traces, saved.times, WINDOW))
        premaps = reader_maps(window_voltage(traces, saved.times, PRE))
        summary.extend(summarize(name, coords, maps, premaps))
        if dataset == 'teco':
            _, _, raw_traces = reader_traces(before, task)
            summary.extend(summarize(f'TeCo task {task[-1]} · before correction', coords,
                                     reader_maps(window_voltage(raw_traces, before.times, WINDOW)),
                                     reader_maps(window_voltage(raw_traces, before.times, PRE))))
            base = 'teco_reader_maps.png' if task == 'task1' else f'teco_{task}_reader_maps.png'
            reader_figure(plt, name, roster, coords, maps, marked(plots, base))
            before_panel = comparison(before, task, f'TeCo task {task[-1]} · before correction')
        panel = comparison(saved, task, name)
        if dataset == 'teco':
            limit = max(np.abs(before_panel[-1]).max(), np.abs(panel[-1]).max()) or 1
            render([before_panel, panel], plots, limits=[limit, limit],
                   filename=f'{task}_scalp_maps_before_after' + SUFFIX,
                   title='TeCo scalp maps · 224–304 ms · same epochs and voltage scale')
        windows, sites, scan_panels, peak = analyze(saved, task, name)
        window_rows.extend(windows)
        site_rows.extend(sites)
        regions.append(panel[1].assign(status='included'))
        tests.append(panel[0])
        panels[task] = (panel, coords, maps)
        scans[task] = (scan_panels, peak)

    pd.DataFrame(summary).to_csv(marked(plots, 'reader_map_diagnostics.csv'), index=False)
    roster_counts = [r if isinstance(r, pd.DataFrame) else pd.DataFrame([r]) for r in regions]
    pd.concat(roster_counts, ignore_index=True).to_csv(marked(plots, 'reader_counts.csv'), index=False)
    if tests:
        pd.concat(tests, ignore_index=True).to_csv(marked(plots, 'electrode_and_region_tests.csv'), index=False)
        sites = pd.concat(site_rows, ignore_index=True)
        sites.to_csv(marked(plots, 'all_window_electrodes.csv'), index=False)
        sites.loc[sites.p_max_t.lt(.05)].to_csv(marked(plots, 'electrodes_surviving_scan.csv'), index=False)
        pd.DataFrame(window_rows).to_csv(marked(plots, 'window_summary.csv'), index=False)

    if not teco_only:
        if not {'task1', 'SR'} <= set(panels):
            raise ValueError('The historical TeCo task 1 / ZuCo SR comparison needs five readers per dataset')
        order = ('SR', 'task1')
        render([panels[t][0] for t in order], plots, filename='matched_scalp_maps_dataset_scales' + SUFFIX,
               title='Word-fixation scalp maps · 224–304 ms · one scale per dataset')
        shared, peaks = ([scans[t][0][i] for t in order] for i in (0, 1))
        limits = [max(np.abs(a[-1]).max(), np.abs(b[-1]).max()) or 1 for a, b in zip(shared, peaks)]
        render(shared, plots, row_windows=[WINDOW] * 2, limits=limits, filename='shared_224_304_ms' + SUFFIX,
               title='Shared reference window · correction across all scanned windows and electrodes')
        render(peaks, plots, row_windows=[scans[t][1] for t in order], limits=limits,
               filename='strongest_windows' + SUFFIX,
               title='Strongest windows by dataset · correction across all scanned windows and electrodes')

        profiles = [(panels[task][1], panels[task][2]) for task in order]
        x, y, support, pooled = common_grid(profiles)
        atomic_npz(marked(plots, 'pooled_grid.npz'), x=x, y=y, common_support=support, maps_uV=pooled)
        pooled_figure(plt, x, y, pooled, marked(plots, 'equal_dataset_maps.png'),
                      heading='ZuCo SR + TeCo task 1 gaze corrected · equal dataset weights · 224–304 ms\n'
                              'Descriptive voltage average · dataset scales can differ')
        _, _, _, grids = interpolated_grids(profiles)
        contrasts = grids[:, 2, support]
        scaled = normalized(contrasts)
        spatial_r = float(np.mean(scaled[0] * scaled[1]))
        shapes = np.full((3, *support.shape), np.nan)
        shapes[:2, support] = scaled
        shapes[2, support] = scaled.mean(axis=0)
        pooled_figure(plt, x, y, shapes, marked(plots, 'normalized_contrast_maps.png'),
                      titles=('ZuCo SR', 'TeCo task 1 corrected', 'Equal mean of shapes'),
                      unit='Spatially standardized contrast (unitless)',
                      heading=f'Positive − negative · 224–304 ms · cross-dataset spatial r = {spatial_r:.2f}')
        delta = np.full_like(pooled, np.nan)
        delta[:, support] = grids[1][:, support] - grids[0][:, support]
        pooled_figure(plt, x, y, delta, marked(plots, 'teco_minus_zuco_maps.png'),
                      heading='TeCo task 1 corrected − ZuCo SR · 224–304 ms\n'
                              'Descriptive difference on common coverage · dataset scales can differ')
        pd.DataFrame([dict(spatial_r=spatial_r, zuco_contrast_rms_uV=np.std(contrasts[0]),
                           teco_contrast_rms_assumed_uV=np.std(contrasts[1]))]).to_csv(
                               marked(plots, 'cross_dataset_pattern_diagnostics.csv'), index=False)

    write_json(marked(plots, 'figures_completed.json'), dict(
        status='completed', tasks=list(tasks), teco_readers=list(readers), zuco_audit_complete=zuco_run is not None,
        teco_preprocessing='Gaze x/y fitted per reader across available tasks with sentence intercepts; '
                           'subtracted before 40 Hz filter and average reference on gaze-covered spans.',
        zuco_map_reference='Verified historical 30 Hz compact first-fixation averages as released' if zuco else None,
        epoch_cohort='Intersected before/after amplitude acceptance; sentence edges without gaze are excluded.',
        interpretation='Ramps assessed on held-out sentences. Gaze-linked neural activity may also be removed.',
        montage='Historical TeCo rotation preserved; native site coordinates and independent dataset scales.'))
    print(f'FIGURES COMPLETE: {plots}', flush=True)
