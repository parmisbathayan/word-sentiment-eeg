"""Summarize completed seed checkpoints and save the review workbook and plots."""
import numpy as np
import pandas as pd

KEYS = ['experiment', 'variant', 'dataset', 'scope', 'target', 'split', 'K', 'train_K', 'model', 'evaluation']
EXPERIMENTS = {
    'E1': 'Does the ZuCo averaging benefit survive TeCo-sized subsampling?',
    'E2': 'Does training on single trials or five-trial averages improve testing on larger averages?',
    'E3': 'Which changes to data, labels, features or averaging improve the TeCo baseline?',
    'E4': 'How much can scores vary when the sentiment labels are shuffled within reader?',
    'E5': 'How consistently does averaging help individual readers?',
}


def read_runs(out, experiment):
    paths = sorted((out / 'fits' / experiment).glob('*/*/*/*/*/*/seed*.csv'))
    if not paths:
        return pd.DataFrame()
    frames = [pd.read_csv(path, dtype={'K': str, 'train_K': str}, keep_default_na=False) for path in paths]
    table = pd.concat(frames, ignore_index=True)
    for col in ('BA', 'macro_F1', 'n_averages', 'n_train_vectors', 'folds'):
        if col not in table:
            table[col] = np.nan
        table[col] = pd.to_numeric(table[col], errors='coerce')
    if table.duplicated(KEYS + ['draw', 'seed']).any():
        raise ValueError(f'Duplicate experimental rows in {experiment}')
    return table


def complete(table):
    return table.loc[table.status.eq('completed') & table.BA.notna()].copy()


def curve_summary(rows):
    clean = complete(rows)
    if clean.empty:
        return pd.DataFrame()
    per_draw = clean.groupby(KEYS + ['draw'], dropna=False, sort=False).agg(
        BA=('BA', 'mean'), seed_SD=('BA', 'std'), BA_min=('BA', 'min'), BA_max=('BA', 'max'),
        macro_F1=('macro_F1', 'mean'), n_averages=('n_averages', 'mean'), n_train_vectors=('n_train_vectors', 'mean'),
        seeds=('seed', 'nunique')).reset_index()
    result = per_draw.groupby(KEYS, sort=False, dropna=False).agg(
        mean_BA=('BA', 'mean'), SD_across_seeds=('seed_SD', 'mean'), min_BA=('BA_min', 'min'),
        max_BA=('BA_max', 'max'), mean_macro_F1=('macro_F1', 'mean'),
        evaluated_samples=('n_averages', 'mean'), train_vectors=('n_train_vectors', 'mean'),
        min_seeds=('seeds', 'min'), draws=('draw', 'nunique'),
        p05_draws=('BA', lambda a: a.quantile(.05)), p95_draws=('BA', lambda a: a.quantile(.95))).reset_index()
    result.loc[result.draws < 2, ['p05_draws', 'p95_draws']] = np.nan
    results = result[result.model == 'fixed_eeg'].copy()
    pre = result[result.model == 'pre_onset'].drop(columns='model').set_index(
        [k for k in KEYS if k != 'model']).mean_BA
    results['pre_onset_mean'] = pre.reindex(pd.MultiIndex.from_frame(results[pre.index.names])).to_numpy()
    dummy = result[result.model == 'dummy'].drop(columns='model').set_index(
        [k for k in KEYS if k != 'model']).mean_BA
    results['dummy_mean'] = dummy.reindex(pd.MultiIndex.from_frame(results[dummy.index.names])).to_numpy()
    return pd.concat([results, result[result.model != 'fixed_eeg']], ignore_index=True)


def chance_band(rows, curves):
    if rows.empty or curves.empty:
        return curves
    null = complete(rows)
    null = null.loc[null.model.eq('fixed_eeg') & null.evaluation.eq('all')]
    keys = ['dataset', 'variant', 'target', 'split', 'K']
    interval = null.groupby(keys).agg(
        chance_p025=('BA', lambda a: a.quantile(.025)), chance_p975=('BA', lambda a: a.quantile(.975)),
        permutations=('seed', 'nunique')).reset_index()
    return curves.merge(interval, on=keys, how='left', validate='many_to_one')


def shrink(rows):
    if rows.empty:
        return pd.DataFrame()
    clean = complete(rows)
    clean = clean.loc[clean.model.eq('fixed_eeg') & clean.evaluation.eq('all') & clean.K.isin(['5', '10', '20'])]
    keys = ['target', 'split', 'dataset', 'variant', 'draw']
    seed_s = clean.groupby(keys + ['seed'], sort=False).agg(S=('BA', 'mean'), ks=('K', 'nunique')).reset_index()
    scored = seed_s.loc[seed_s.ks.eq(3)].groupby(keys, sort=False).agg(
        S=('S', 'mean'), seeds=('seed', 'nunique')).reset_index()
    rows = []
    if scored.empty:
        return pd.DataFrame()
    for (target, split), scores in scored.groupby(['target', 'split'], sort=False):
        teco = scores.loc[scores.dataset.eq('teco') & scores.seeds.eq(10), 'S']
        full = scores.loc[scores.variant.eq('full_zuco') & scores.seeds.eq(10), 'S']
        for variant in ('trial_matched', 'word_matched'):
            samples = scores.loc[scores.variant.eq(variant) & scores.seeds.eq(10), 'S']
            reference = teco.iloc[0] if len(teco) else np.nan
            percentile = 100 * ((samples < reference).sum() + (samples == reference).sum() / 2) / len(samples) if (
                len(samples) and np.isfinite(reference)) else np.nan
            rows.append(dict(target=target, split=split, variant=variant, complete_draws=len(samples),
                             teco_S=reference, full_zuco_S=full.iloc[0] if len(full) else np.nan,
                             shrink_mean_S=samples.mean(), shrink_p05_S=samples.quantile(.05),
                             shrink_p95_S=samples.quantile(.95), teco_percentile=percentile))
    return pd.DataFrame(rows)


def promising(out, transferable):
    a, b = read_runs(out, 'E1'), read_runs(out, 'E3')
    if a.empty or b.empty:
        return {}
    ks = ['5', '10', '20']
    keys = ['target', 'split', 'K', 'seed']
    a = complete(a)
    a = a.loc[a.dataset.eq('teco') & a.model.eq('fixed_eeg') & a.evaluation.eq('all') & a.K.isin(ks)]
    b = complete(b)
    b = b.loc[b.dataset.eq('teco') & b.model.eq('fixed_eeg') & b.evaluation.eq('all')
              & b.variant.isin(transferable) & b.K.isin(ks)]
    merged = b.merge(a[keys + ['BA']], on=keys, suffixes=('', '_baseline'), validate='many_to_one')
    merged['delta'] = merged.BA - merged.BA_baseline
    mean = merged.groupby(['target', 'variant']).delta.agg(['size', 'mean']).reset_index()
    eligible = mean.loc[mean['size'].ge(60) & mean['mean'].gt(0)]
    return {target: values.sort_values(['mean', 'variant'], ascending=[False, True]).variant.head(3).tolist()
            for target, values in eligible.groupby('target')}


def settings_table(curves):
    if curves.empty:
        return pd.DataFrame()
    main = curves[curves.model.eq('fixed_eeg')]
    baseline = main.loc[main.experiment.eq('E1') & main.draws.eq(1)
                        & main.variant.isin(['task1_baseline', 'full_zuco']) & main.evaluation.eq('all')]
    keys = ['dataset', 'target', 'split', 'K']
    columns = keys + ['mean_BA', 'mean_macro_F1', 'evaluated_samples']
    left = main.loc[main.experiment.eq('E3')].copy()
    result = left.merge(baseline[columns], on=keys, how='left', suffixes=('', '_baseline'), validate='many_to_one')
    result['delta_BA'] = result.mean_BA - result.mean_BA_baseline
    return ordered(result, ['variant', 'dataset', 'target', 'split', 'K'])


def ordered(frame, keys):
    if frame.empty:
        return frame
    def values(col):
        if col.name != 'K':
            return col
        return col.map(lambda size: float(size) if size.isdecimal() else 99 if size == 'max40' else 100)
    return frame.sort_values(keys, key=values, kind='stable')


def reader_table(curves):
    if curves.empty:
        return pd.DataFrame()
    use = curves.loc[curves.experiment.eq('E5') & curves.model.eq('fixed_eeg')
                     & curves.evaluation.str.startswith('reader:')].copy()
    if use.empty:
        return use
    use['reader'] = use.evaluation.str.removeprefix('reader:')
    keys = ['dataset', 'target', 'split', 'K']
    use['is_above_50'] = use.mean_BA > .5
    count = use.groupby(keys).agg(readers_evaluated=('reader', 'nunique'),
                                  readers_above_50=('is_above_50', 'sum')).reset_index()
    return ordered(use.merge(count, on=keys, validate='many_to_one').drop(columns=['evaluation', 'is_above_50']),
                   ['dataset', 'split', 'K', 'reader'])


def workbook(out, sheets):
    # This generator runs on Colab, where the desktop artifact runtime is unavailable.
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    titles = {
        'Start here': 'Sentiment averaging experiments',
        'Curves': 'Balanced accuracy and macro-F1 by averaging size',
        'ZuCo shrink': 'ZuCo subsampled to TeCo size',
        'TeCo settings': 'TeCo settings and matched baseline',
        'Per reader': 'Sentiment classification by reader',
    }
    book = Workbook()
    book.remove(book.active)
    for title, frame in sheets.items():
        sheet = book.create_sheet(title)
        heading = {'evaluated_samples': 'Number of evaluated samples', 'train_vectors': 'Training vectors',
                   'mean_BA': 'Mean BA', 'mean_macro_F1': 'Mean macro-F1'}
        columns = frame.columns.tolist()
        if not columns:
            columns = ['Status']
        sheet.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max(2, len(columns)))
        sheet['A2'] = titles[title]
        sheet['A2'].font = Font(name='Arial', bold=True, size=14, color='243B53')
        sheet.row_dimensions[2].height = 23
        if len(columns) > 2:
            sheet.merge_cells(start_row=3, start_column=1, end_row=3, end_column=len(columns))
            sheet['A3'] = ('See the long CSV for unavailable folds and reasons.'
                           if title != 'Start here' else 'TeCo Task 1 and ZuCo SR with historical EEG features')
            sheet['A3'].font = Font(name='Arial', size=11, color='315C80')
        for j, column in enumerate(columns, 1):
            sheet.cell(row=5, column=j, value=heading.get(column, column))
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = 'C6' if len(columns) > 3 else 'A6'
        for cell in sheet[5][:len(columns)]:
            cell.font = Font(name='Arial', bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='243B53')
            cell.alignment = Alignment(vertical='center', wrap_text=True)
        sheet.row_dimensions[5].height = 32
        group = next((k for k in (('variant', 'experiment') if title == 'TeCo settings'
                                   else ('experiment', 'dataset', 'variant')) if k in frame), None)
        last = None
        for i, row in enumerate(frame.itertuples(index=False, name=None), 6):
            values = [None if pd.isna(item) else item for item in row]
            sheet.append(values)
            new = group is not None and values[columns.index(group)] != last
            last = values[columns.index(group)] if group is not None else None
            for j, cell in enumerate(sheet[i], 1):
                name = columns[j - 1].lower()
                cell.font = Font(name='Arial', color='FFFFFF' if new else '203951', size=11, bold=new)
                cell.alignment = Alignment(vertical='center', wrap_text=title == 'Start here')
                if new:
                    cell.fill = PatternFill('solid', fgColor='315C80')
                elif i % 2:
                    cell.fill = PatternFill('solid', fgColor='F3F7FA')
                if isinstance(cell.value, (int, float)) and (name in {
                        'mean_ba', 'sd_across_seeds', 'min_ba', 'max_ba', 'mean_macro_f1', 'pre_onset_mean',
                        'dummy_mean', 'mean_ba_baseline', 'mean_macro_f1_baseline', 'delta_ba',
                        'teco_s', 'full_zuco_s', 'shrink_mean_s', 'shrink_p05_s', 'shrink_p95_s'
                    } or name.startswith(('chance_p', 'p05_draws', 'p95_draws'))):
                    if not any(s in name for s in ('seed', 'samples', 'vectors', 'percentile', 'permutations')):
                        cell.number_format = '0.0%'
            sheet.row_dimensions[i].height = 35 if title == 'Start here' else 17
        if len(frame):
            sheet.auto_filter.ref = f'A5:{get_column_letter(len(columns))}{5 + len(frame)}'
        for j, column in enumerate(columns, 1):
            sample = frame[column].head(200).astype(str) if column in frame else pd.Series(dtype=str)
            width = min(36, max(13, len(heading.get(column, column)) + 3, int(sample.str.len().max()) + 2 if len(sample) else 12))
            if title == 'Start here':
                width = {'experiment': 14, 'question': 76, 'main_result': 84}.get(column, 22)
            sheet.column_dimensions[get_column_letter(j)].width = width
    target = out / 'Sentiment_Averaging_Experiments_v1.xlsx'
    tmp = out / 'Sentiment_Averaging_Experiments_v1.tmp.xlsx'
    book.save(tmp)
    check = load_workbook(tmp, read_only=True)
    assert check.sheetnames == list(sheets)
    for tab, frame in sheets.items():
        assert check[tab].max_row == len(frame) + 5
    check.close()
    tmp.replace(target)


def figures(out, curves):
    if curves.empty:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    take = curves.loc[curves.experiment.eq('E1') & curves.model.eq('fixed_eeg') & curves.evaluation.eq('all')]
    x_order = ['1', '2', '3', '5', '7', '10', '15', '20', '25', '30', '40', 'max40']
    palette = {'task1_baseline': ('TeCo task 1', '#a35343'), 'full_zuco': ('Full ZuCo SR', '#1b617e'),
               'trial_matched': ('Trial-matched ZuCo', '#149481'), 'word_matched': ('Occurrence-matched ZuCo', '#725b9d')}
    for target, frame in take.groupby('target'):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained', sharey=True)
        for mode, ax in zip(('reader', 'sentence', 'word', 'familiar'), axes.flat):
            subset = frame.loc[frame.split.eq(mode)]
            for variant, (label, color) in palette.items():
                values = subset.loc[subset.variant.eq(variant)].set_index('K').reindex(x_order)
                y = values.mean_BA.to_numpy(float)
                if np.isfinite(y).any():
                    ax.plot(range(len(x_order)), y * 100, 'o-', ms=3, color=color, label=label)
                    if np.isfinite(values.p05_draws).any():
                        ax.fill_between(range(len(x_order)), values.p05_draws * 100,
                                        values.p95_draws * 100, color=color, alpha=.12)
                if variant in {'task1_baseline', 'trial_matched'} and 'chance_p025' in values and np.isfinite(values.chance_p025).any():
                    band = 'TeCo shuffle band' if variant == 'task1_baseline' else 'Trial-matched ZuCo draw 1 shuffle band'
                    ax.fill_between(range(len(x_order)), values.chance_p025 * 100, values.chance_p975 * 100,
                                    color='0.55' if variant == 'task1_baseline' else color, alpha=.16, label=band)
            chance = 100 / (3 if target == 'sentiment_three_class' else 2)
            ax.axhline(chance, color='.4', ls='--', lw=.8)
            ax.set(title={'reader': 'Unseen readers', 'sentence': 'Unseen sentences', 'word': 'Unseen words',
                          'familiar': 'Familiar identities'}[mode], xticks=range(len(x_order)),
                   xticklabels=[s.replace('max', 'Max') for s in x_order], xlabel='Trials per class average',
                   ylabel='Balanced accuracy (%)')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            axes.flat[0].legend(fontsize=8, loc='best')
        fig.suptitle(target.replace('_', ' ').title() + ' · available three-fold seeds')
        fig.savefig(out / f'{target}_averaging.png', dpi=165)
        plt.close(fig)


def report(out):
    runs = {e: read_runs(out, e) for e in EXPERIMENTS}
    for experiment, table in runs.items():
        if not table.empty:
            table.rename(columns={'scope': 'task_scope', 'macro_F1': 'macro-F1',
                                  'n_averages': 'N averages', 'n_train_vectors': 'N train vectors'}).to_csv(
                                      out / f'{experiment}_long.csv.gz', index=False, compression='gzip')
    populated = [t for t in runs.values() if not t.empty]
    all_rows = pd.concat(populated, ignore_index=True) if populated else pd.DataFrame()
    curves = chance_band(runs['E4'], curve_summary(all_rows)) if populated else pd.DataFrame()
    curves = ordered(curves, ['experiment', 'variant', 'dataset', 'target', 'split', 'K', 'model'])
    shrinkage = shrink(runs['E1'])
    settings = settings_table(curves)
    readers = reader_table(curves)
    overview = []
    for experiment, question in EXPERIMENTS.items():
        data = runs[experiment]
        valid = complete(data) if not data.empty else data
        status = 'Awaiting seed checkpoints' if data.empty else f'{len(valid):,} complete result rows of {len(data):,} saved'
        if not valid.empty:
            primary = valid.loc[valid.target.eq('sentiment_binary') & valid.model.eq('fixed_eeg')
                                & valid.evaluation.eq('all')]
            if experiment == 'E4' and not primary.empty:
                status += f'. Shuffled-label mean {primary.BA.mean():.1%} across available conditions.'
            elif not primary.empty:
                mean = primary.groupby(['variant', 'dataset', 'split', 'K', 'train_K']).BA.mean()
                top = mean.idxmax()
                status += f'. Highest available polarity mean {mean.max():.1%} ({top[1]}, {top[0]}, {top[2]}, K={top[3]}).'
        overview.append(dict(experiment=experiment, question=question, main_result=status))
    overview.extend([
        dict(experiment='Metrics', question='Balanced accuracy and macro-F1 are proportions.',
             main_result='Number of evaluated samples is summed across three folds per regrouping. Samples are individual trials or true-label averages.'),
        dict(experiment='Coverage', question='Partial or unavailable folds stay in the long CSV.',
             main_result='The workbook and figures summarize complete three-fold seed results only. Check min_seeds, draws and permutations for progress.'),
        dict(experiment='Interpretation', question='The underlying EEG is from the pre-gaze-correction archive.',
             main_result='Averages are constructed using known classes. The settings search and label-shuffle ranges are exploratory.'),
    ])
    workbook(out, {'Start here': pd.DataFrame(overview), 'Curves': curves, 'ZuCo shrink': shrinkage,
                   'TeCo settings': settings, 'Per reader': readers})
    figures(out, curves)
    curves.to_csv(out / 'curves.csv', index=False)
    shrinkage.to_csv(out / 'zuco_shrink.csv', index=False)
    print(f'Saved workbook, tables and available figures under {out}', flush=True)
