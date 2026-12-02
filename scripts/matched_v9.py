"""Run v9 counterparts on ZuCo SR and agent-labelled TeCo task-1 nouns."""
import argparse
from collections import defaultdict
import csv
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import analyze_trial_archive as archive_tools
import linguistic_targets as linguistic
import matched_v9_fixations as fixations
import review_controls as controls
import review_fixations as paired
import teco_average40 as initial
import teco_classification_sweep as sweep
import teco_other_targets as other
import teco_spatial40 as spatial
from word_sentiment_eeg.common import file_digest

RESULTS = Path('Results/word_sentiment_eeg')
BUDGET = 480_000_000
SENTIMENT = ('sentiment_binary', 'neutral_nonneutral', 'sentiment_three_class')
LINGUISTIC = ('pos', 'content_function', 'word_identity5', 'word_identity10')
KEYS = ['sentence_key', 'word_index']
LEGACY_RUNNER_SHA256 = 'd87b08b5dc9163dbcb7b394237340ad1dde707e43aa06f2bfe3f7f306698a133'


def resume_summary_csv(store, relative, frame):
    # Fresh scores use metric insertion order. Scores restored from sorted JSON
    # have alphabetical keys. Reproduce the saved header before checking bytes.
    path = store.root / relative
    if path.is_file():
        with path.open(encoding='utf-8', newline='') as stream:
            columns = next(csv.reader(stream), [])
        if len(columns) == len(frame.columns) and set(columns) == set(frame.columns):
            frame = frame.loc[:, columns]
    initial.csv(store, relative, frame)


def save_protocol(store, protocol):
    path = store.root / 'protocol.json'
    if path.is_file():
        legacy = {**protocol, 'code': {**protocol['code'], 'matched_v9.py': LEGACY_RUNNER_SHA256}}
        try:
            existing = other.read(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass  # The immutable store checks whether it can repair a torn prefix.
        else:
            if existing == legacy:
                print('KEEP VERIFIED PROTOCOL: compatible summary serialization repair', flush=True)
                return
    store.json('protocol.json', protocol)


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype={'event_id': str, 'sentence_key': str})


def frozen_sentiment(thesis, meta, target):
    path = thesis / RESULTS / 'classification_similarity/zuco/SR/cases'
    kind = 'binary' if target == 'sentiment_binary' else 'three_class'
    case = path / f'word_agreement__{kind}__sentence__post__logistic'
    roster_path = case / 'predictions.csv.gz'
    marker = other.read(case / 'result.json')
    if file_digest(roster_path) != marker['checksums'][roster_path.name]:
        raise ValueError('ZuCo frozen sentiment roster checksum mismatch')
    roster = read_csv(roster_path)
    counts = roster.truth.value_counts().to_dict()
    expected = {'positive', 'negative'} if kind == 'binary' else {'positive', 'negative', 'neutral'}
    if roster.event_id.duplicated().any() or set(counts) != expected or counts != marker['score']['class_counts']:
        raise ValueError('ZuCo frozen sentiment class counts or event IDs differ')
    labels = meta.event_id.map(roster.set_index('event_id').truth)
    present = labels.notna()
    reference_readers = meta.event_id.map(roster.set_index('event_id').subject)
    if not meta.loc[present, 'subject'].eq(reference_readers[present]).all():
        raise ValueError('ZuCo frozen sentiment reader mismatch')
    if target == 'neutral_nonneutral':
        labels.loc[present & labels.ne('neutral')] = 'nonneutral'
    return labels, dict(roster_sha256=file_digest(roster_path), frozen_counts=counts,
                        dropped_events=len(roster)-int(present.sum()))


def select(meta, features, labels):
    mask = labels.notna().to_numpy()
    table = meta.loc[mask].reset_index(drop=True)
    values = labels.loc[mask].astype(str)
    classes = sorted(set(values))
    if len(classes) < 2:
        raise ValueError('Fewer than two eligible classes')
    return table, pd.Categorical(values, categories=classes).codes.astype(int), {
        name: values[mask] for name, values in features.items()
    }, classes


def matched_binary_inputs(thesis, meta, y, vectors, classes, store):
    """Reuse the published TeCo evaluators with ZuCo montage and frozen labels."""
    archive = thesis / RESULTS / 'trial_archive_125hz'
    montage = pd.read_csv(archive / 'zuco_channel_regions.csv')
    if montage.channel.duplicated().any() or set(montage.region) != set(archive_tools.REGIONS):
        raise ValueError('ZuCo channel/region map invalid')
    table = meta.assign(truth=np.asarray(classes)[y]).reset_index(drop=True)
    flag = controls.metadata_four(table)[:, -1]
    nuisance = table.assign(control_numeric=flag)[list(archive_tools.NUISANCE)].apply(
        pd.to_numeric, errors='coerce'
    ).to_numpy(np.float32)
    baseline = dict(post=vectors['regional_bins'], pre=vectors['pre_control'], nuisance=nuisance)
    old_store = Partition(store, 'binary_protocols/initial')
    rows, missing = initial.analyze(table, baseline, old_store)
    initial_results = []
    for row in rows:
        key = f"{row['split']}__max{row['maximum_trials']}__{row['feature']}__{row['model']}"
        saved = other.read(old_store.root / 'cases' / key / 'result.json')
        confusion = np.asarray(saved['confusion'])
        f1 = np.divide(2 * confusion.diagonal(), confusion.sum(0) + confusion.sum(1),
                       out=np.zeros(len(confusion)), where=(confusion.sum(0) + confusion.sum(1)) > 0).mean()
        initial_results.append({**row, 'macro_f1': float(f1)})
    resume_summary_csv(store, 'initial.csv', pd.DataFrame(initial_results))
    initial.csv(store, 'initial_unavailable.csv', pd.DataFrame(missing))

    full_store = Partition(store,'binary_protocols/advanced_all')
    full = sweep.load_features(thesis, table, montage, full_store, 'zuco', 'SR')
    selected_features = {f'advanced_{k}': v for k, v in full.items() if k != 'pre_control'}
    try:
        cohort, base, counts = spatial.cohort(table, baseline)
    except ValueError as error:
        initial.csv(store,'binary_cohort_unavailable.csv',pd.DataFrame([dict(reason=str(error))]))
        return selected_features
    initial.csv(store, 'binary_reader_cohort.csv', counts)
    spatial_store = Partition(store,'binary_protocols/spatial')
    post, pre = spatial.cached_channel_means(archive, cohort, montage, spatial_store, 'zuco', 'SR')
    results = spatial.evaluate(cohort, spatial.spatial_features(post, pre, base, montage), spatial_store)
    for row in results:
        case = f"size{row['size']:02d}/repeat{row['regrouping']:02d}/{row['variant']}/predictions.csv.gz"
        pred = read_csv(spatial_store.root / case)
        row['macro_f1'] = float(f1_score(pred.truth, pred.prediction, average='macro', zero_division=0))
    resume_summary_csv(store, 'spatial.csv', pd.DataFrame(results))

    sweep_store = Partition(store,'binary_protocols/sweep')
    indices = pd.Index(table.event_id).get_indexer(cohort.event_id)
    advanced = {k:v[indices] for k,v in full.items()}
    advanced['nuisance'] = base['nuisance']
    # The ZuCo archive may lack control status. Use the available columns only
    # for descriptive controls, and keep nonfinite nuisance out of residual fits.
    for key in ['channels_224_304', 'regional_bins']:
        advanced['residual_' + key] = np.concatenate([advanced[key], advanced['nuisance']], axis=1)
    rows, choices = sweep.evaluate(cohort, advanced, sweep_store)
    result = []
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row['mode'], row['size'], row['variant']].append(row)
    for (mode, size, variant), items in by_condition.items():
        complete = [r for r in items if r['status'] == 'completed']
        info = dict(mode=mode, size=size, variant=variant, completed_folds=len(complete))
        if len(complete) == 3:
            y_true = np.concatenate([r['truth'] for r in complete])
            pred = np.concatenate([r['prediction'] for r in complete])
            info.update(balanced_accuracy=float(balanced_accuracy_score(y_true, pred)),
                        macro_f1=float(f1_score(y_true, pred, average='macro', zero_division=0)),
                        test_examples=len(y_true))
        result.append(info)
    initial.csv(store, 'sweep.csv', pd.DataFrame(result))
    initial.csv(store, 'sweep_choices.csv', pd.DataFrame(choices))
    # The familiar/unseen-reader binary fits need advanced features for the
    # full frozen binary roster, including readers outside the spatial cohort.
    return selected_features


class Partition:
    """Keep subprotocol paths separate and charge all files to one storage cap."""
    def __init__(self, parent, prefix):
        self.parent = parent
        self.prefix = Path(prefix)
        self.root = parent.root / self.prefix

    def bytes(self, path, data):
        return self.parent.bytes(self.prefix / path,data)

    def json(self, path, data):
        return self.parent.json(self.prefix / path,data)


def semantic_labels(meta, path):
    import hashlib
    annotations = read_csv(path)
    required = {*KEYS, 'normalized_word_sha256', 'semantic_class', 'annotation_status'}
    if not required <= set(annotations) or annotations.duplicated(KEYS).any():
        raise ValueError('Invalid or duplicate agent annotation records')
    if not annotations.annotation_status.eq('agent_context_reviewed').all():
        raise ValueError('Unreviewed TeCo annotations in supplied file')
    if not set(annotations.semantic_class) <= {'physical', 'abstract', 'uncertain', 'not_common_noun'}:
        raise ValueError('Unknown agent semantic class')
    annotations['word_index'] = pd.to_numeric(annotations.word_index, errors='raise').astype(int)
    merged = meta[KEYS + ['word']].merge(annotations[list(required)], on=KEYS, how='left',
                                        sort=False, validate='many_to_one')
    expected = merged.word.map(lambda word: hashlib.sha256(linguistic.normalize(word).encode()).hexdigest())
    joined = merged.annotation_status.notna()
    if not expected[joined].eq(merged.loc[joined, 'normalized_word_sha256']).all():
        raise ValueError('TeCo annotation token fingerprints do not match fixation metadata')
    labels = merged.semantic_class.where(merged.semantic_class.isin(['physical', 'abstract']))
    return labels, dict(annotation_sha256=file_digest(path), reviewed_source_occurrences=len(annotations),
                        eligible_fixations=int(labels.notna().sum()), unjoined_fixations=int((~joined).sum()),
                        source_class_counts=annotations.semantic_class.value_counts().to_dict())


def evaluate_target(table, y, vectors, classes, plan, store, name, linguistic_protocol=False):
    kwargs = dict(splitter=linguistic.safe_splits, scorer=linguistic.limited_score) if linguistic_protocol else {}
    rows, _, missing = other.evaluate(table, y, vectors, classes, plan, store, name, **kwargs)
    counts = table.assign(target=np.asarray(classes)[y]).groupby('target').size().to_dict()
    examples = []
    for code, label in enumerate(classes):
        words = table.loc[y==code,'word'].astype(str).drop_duplicates().head(4).tolist()
        examples.append(dict(label=label,words=words))
    store.json(f'targets/{name}.json', dict(available_trials=len(table), class_counts=counts,
                                         plan=plan, examples=examples))
    initial.csv(store, f'scores/{name}.csv', other.summarize(rows))
    initial.csv(store, f'choices/{name}.csv', pd.DataFrame([
        {k: row[k] for k in ('mode','fold','size','input','model','status')}
        for row in rows if row['variant']=='selected_eeg']))
    initial.csv(store, f'unavailable/{name}.csv', pd.DataFrame(missing))
    return rows


def occurrence_duration(meta, store):
    duration = meta.assign(_value=pd.to_numeric(meta.first_fixation_duration_ms, errors='coerce'))
    duration = duration.loc[np.isfinite(duration._value) & duration._value.gt(0)]
    group = duration.groupby(controls.identities(duration))
    duration = duration.loc[group.subject.transform('nunique').ge(3)].copy()
    median = duration.groupby(controls.identities(duration))._value.transform('median')
    result, unavailable = [], []
    for threshold in (150, 200, 250):
        rows, missing = controls.run_standalone(duration, np.where(median<threshold,0,1),
                                               ['short_median','long_median'],
                                               f'fixation_{threshold}_occurrence_median',store)
        result.extend(rows); unavailable.extend(missing)
    return result, unavailable


def run_zuco(thesis, store, groups):
    meta, vectors, raw, source = linguistic.load_pool(thesis, 'zuco', 'SR')
    store.json('source.json', source)
    occurrence_result, occurrence_missing = [], []
    if 'classification' in groups:
        token_source, excluded = linguistic.source_tokens(raw)
        store.json('labels/excluded_source_sentences.json', excluded)
        saved = thesis/RESULTS/'linguistic_targets/labels/en'
        label_path = saved/'words.csv.gz'
        marker = other.read(saved/'complete.json')
        if marker['sha256'] != file_digest(label_path):
            raise ValueError('Saved ZuCo linguistic annotations failed checksum')
        pos_labels = read_csv(label_path)
        joined = linguistic.attach(meta, pos_labels)
        for name in (*SENTIMENT, 'reader_identity', 'fixation_150', 'fixation_200', 'fixation_250', *LINGUISTIC):
            print('MATCHED V9 TARGET', name, flush=True)
            if name in LINGUISTIC:
                table, y, x, classes, plan, _ = linguistic.target_data(name, joined, vectors, raw, token_source)
            else:
                plan = other.PLAN[name].copy()
                if name in SENTIMENT:
                    labels, proof = frozen_sentiment(thesis, meta, name)
                    store.json(f'labels/{name}.json', proof)
                    plan['modes'] = ['familiar', 'reader']
                    # The old familiar binary grid additionally uses 5 and 20.
                    plan['sizes'] = other.PLAN[name]['sizes']
                elif name == 'reader_identity':
                    labels = meta.subject
                else:
                    duration = pd.to_numeric(meta.first_fixation_duration_ms, errors='coerce')
                    valid = np.isfinite(duration) & duration.gt(0)
                    labels = pd.Series(np.where(duration<int(name.rsplit('_',1)[1]),'short','long')).where(valid)
                table, y, x, classes = select(meta, vectors, labels)
            if name == 'sentiment_binary':
                x.update(matched_binary_inputs(thesis, table, y, x, classes, store))
                evaluate_target(table,y,x,classes,dict(modes=['familiar'],sizes=plan['sizes']),
                                store,'sentiment_binary_familiar')
                evaluate_target(table,y,x,classes,dict(modes=['reader'],sizes=[1,10,40,'max40']),
                                store,'sentiment_binary_reader')
            else:
                evaluate_target(table,y,x,classes,plan,store,name,name in LINGUISTIC)
            if name in (*SENTIMENT,*LINGUISTIC):
                sizes=[1,5,10,20,40,'max40'] if name=='sentiment_binary' else None
                result, missing = controls.run_standalone(table,y,classes,name,store,sizes)
                occurrence_result.extend(result); occurrence_missing.extend(missing)
        result, missing = occurrence_duration(meta,store)
        initial.csv(store,'occurrence_controls.csv',pd.DataFrame(occurrence_result + result))
        initial.csv(store,'occurrence_unavailable.csv',pd.DataFrame(occurrence_missing + missing))
        numeric, unavailable = controls.run_numeric(meta,vectors,store)
        initial.csv(store,'numeric.csv',pd.DataFrame(numeric))
        initial.csv(store,'numeric_unavailable.csv',pd.DataFrame(unavailable))
    if 'fixations' in groups:
        pairs, post, pre, missing = fixations.prepare(thesis, meta, vectors, store)
        result, unavailable = (paired.analyze_pairs(pairs,post,pre,store) if pairs is not None else ([],[]))
        store.json('paired_cohort.json',dict(pairs=0 if pairs is None else len(pairs),
            words=[] if pairs is None else pairs.word.astype(str).drop_duplicates().head(4).tolist(),
            readers=0 if pairs is None else int(pairs.subject.nunique())))
        initial.csv(store,'paired.csv',pd.DataFrame(result))
        initial.csv(store,'paired_unavailable.csv',pd.DataFrame(missing + unavailable))


def run_teco(thesis, store, path):
    meta, vectors, raw, source = linguistic.load_pool(thesis, 'teco', 'task1')
    source_tokens, excluded = linguistic.source_tokens(raw)
    _, inventory = semantic_labels(source_tokens, path)
    if inventory['unjoined_fixations'] or inventory['reviewed_source_occurrences'] != len(source_tokens):
        raise ValueError('Annotated source coverage differs from the full aligned TeCo task-1 token inventory')
    labels, proof = semantic_labels(meta,path)
    proof['excluded_token_conflict_sentences']=excluded
    store.json('source.json',dict(archive=source,annotations=proof))
    table, y, x, classes = select(meta,vectors,labels)
    if classes != ['abstract','physical']:
        raise ValueError('Missing either physical or abstract noun class')
    plan = dict(modes=['familiar','sentence','reader','word'],sizes=[1,10,'max40'])
    evaluate_target(table,y,x,classes,plan,store,'semantic_nouns',True)
    result, missing = controls.run_standalone(table,y,classes,'semantic_nouns',store)
    initial.csv(store,'occurrence_controls.csv',pd.DataFrame(result))
    initial.csv(store,'occurrence_unavailable.csv',pd.DataFrame(missing))
    reference = thesis / RESULTS / 'linguistic_targets'
    completion = other.read(reference/'complete.json')
    if completion['status']!='completed' or file_digest(reference/'summary.csv')!=completion['checksums']['summary.csv']:
        raise ValueError('Historical ZuCo semantic baseline checksum failed')
    scores = read_csv(reference/'summary.csv')
    nouns = scores.loc[scores.target.eq('semantic_nouns')].copy()
    if nouns.empty:raise ValueError('Historical ZuCo semantic baseline is missing')
    initial.csv(store,'zuco_sr_wordnet_reference.csv',nouns)


def main():
    import fcntl
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thesis-root', type=Path, required=True)
    parser.add_argument('--phase', choices=['zuco','fixations','teco'], required=True)
    parser.add_argument('--teco-labels', type=Path)
    parser.add_argument('--free-drive-bytes', type=int, required=True)
    args = parser.parse_args()
    if args.phase == 'teco' and not args.teco_labels:
        parser.error('--teco-labels is required for the TeCo phase')
    root = args.thesis_root / RESULTS / 'matched_v9' / args.phase
    store = other.ImmutableStore(root, BUDGET)
    if args.free_drive_bytes < max(0,BUDGET-store.used):
        raise OSError(f'Reserve up to {BUDGET/1e6:.0f} MB for this phase')
    with (Path(tempfile.gettempdir()) / ('matched-v9-'+args.phase+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scripts = ('matched_v9.py','matched_v9_fixations.py','teco_other_targets.py','linguistic_targets.py',
                   'teco_average40.py','teco_spatial40.py','teco_classification_sweep.py','review_controls.py',
                   'review_fixations.py','analyze_trial_archive.py')
        save_protocol(store,dict(phase=args.phase, code={p:file_digest(ROOT/'scripts'/p) for p in scripts},
            labels=file_digest(args.teco_labels) if args.teco_labels else None,
            versions={p:version(p) for p in ('numpy','pandas','scipy','scikit-learn')},
            method='TeCo contextual agent labels differ from historical English WordNet consensus; compare with this limitation.'))
        marker = root/'complete.json'
        if marker.is_file():
            for path, digest in other.read(marker)['checksums'].items():
                if file_digest(root/path)!=digest:raise ValueError(f'Completed file checksum mismatch: {path}')
            print('KEEP COMPLETED PHASE:',args.phase,flush=True)
            return
        if args.phase == 'teco':run_teco(args.thesis_root,store,args.teco_labels)
        else:run_zuco(args.thesis_root,store,
                      ['classification'] if args.phase=='zuco' else ['fixations'])
        files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.csv','.json')
                       and not any(x in p.parts for x in ('fits','cache','binary_protocols')))
        store.json('complete.json',dict(status='completed',checksums={
            str(p.relative_to(root)):file_digest(p) for p in files}))
        print('MATCHED V9 PHASE COMPLETE:',root,flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
