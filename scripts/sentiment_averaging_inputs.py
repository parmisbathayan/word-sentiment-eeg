"""Load verified first-fixation caches and prepare the optional native EEG variants."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

import analyze_trial_archive as archive
import classify_all_reading_tasks as baseline
import cross_dataset_rsa_all_tasks as original
import linguistic_targets as ling
import teco_other_targets as model
from word_sentiment_eeg.common import atomic_npz, digest, file_digest, write_json
from word_sentiment_eeg.erp import locate
from word_sentiment_eeg.teco import NATIVE_HZ, find_raw_files, orient_native
from word_sentiment_eeg.three_level_erp import preprocess40
from word_sentiment_eeg.trial_archive import TIMES_MS, make_epoch

ROOT = Path(__file__).resolve().parents[1]
EXTRA_FEATURES = ('window_224_304', 'window_280_360', 'window_224_304_central', 'window_224_304_whole_head')
WINDOWS = ((224, 304), (280, 360))
TASK1 = {'teco': 'task1', 'zuco': 'SR'}


@dataclass
class Study:
    meta: pd.DataFrame
    y: np.ndarray
    classes: list
    x: dict
    nuisance: np.ndarray

    def take(self, indices):
        return Study(self.meta.iloc[indices].reset_index(drop=True), self.y[indices],
                     self.classes, {name: x[indices] for name, x in self.x.items()}, self.nuisance[indices])

    @classmethod
    def from_cache(cls, meta, data, dataset, scope, target, variant):
        names = baseline.SENTIMENT[target]
        column = target if variant not in {'contextual_wider', 'source_sentence'} else variant
        truth = meta[column]
        if column != target and target == 'neutral_nonneutral':
            truth = truth.replace({'negative': 'nonneutral', 'positive': 'nonneutral'})
        keep = meta.dataset.eq(dataset) & truth.isin(names)
        if scope != 'pooled':
            keep &= meta.task.eq(scope)
        elif not set(baseline.TASKS[dataset]) <= set(meta.loc[keep, 'task']):
            raise ValueError(f'No eligible {target} labels or EEG for at least one {dataset} task')
        rows = np.flatnonzero(keep)
        chosen = meta.iloc[rows].reset_index(drop=True)
        if len(rows) == 0 or set(truth.iloc[rows]) != set(names):
            raise ValueError(f'Missing required labels for {dataset}/{scope}/{column}')
        arrays = model.regional_inputs(data['post'][rows], data['pre'][rows])
        for feature in EXTRA_FEATURES:
            if feature in data and np.isfinite(data[feature][rows]).all():
                arrays[feature] = data[feature][rows]
        return cls(chosen, pd.Categorical(truth.iloc[rows], categories=names).codes.astype(int), names,
                   arrays, data['nuisance'][rows])

    def require(self, key):
        if key not in self.x:
            raise ValueError(f'{key} missing for this cohort. Run the optional exact-window cache preparation.')
        if set(self.y) != set(range(len(self.classes))):
            raise ValueError('A required class has no eligible trials')


def contextual_and_sentence(thesis, metadata):
    data = metadata.copy()
    data['contextual_wider'] = ''
    data['source_sentence'] = ''
    archive_root = thesis / baseline.RESULTS / 'trial_archive_125hz'
    native = thesis / 'gpt uploaded files/word_sentiment_eeg/teco/word_labels.csv'
    if not native.is_file():
        native = thesis / baseline.RESULTS / 'teco_v1_word_erp_compact/word_labels.csv'
    for dataset, task in TASK1.items():
        part = data[data.dataset.eq(dataset) & data.task.eq(task)]
        # Preserve already reviewed contextual labels even when they disagree
        # with the isolated-word label. Never merge votes across sources.
        part, _ = archive.attach_available_labels(part.copy(), archive_root, thesis, dataset, task)
        part = part.set_index('event_id').loc[data.loc[data.dataset.eq(dataset) & data.task.eq(task), 'event_id']]
        valid = (~archive.boolean(part.amplitude_over_100_uV)
                 & part.annotation_alignment_warning.astype(str).isin(['', 'nan'])
                 & part.annotation_status.isin(['agent_reviewed_not_human_gold', 'human_reviewed']))
        truth = part.contextual_word_class.where(valid & part.contextual_word_class.isin(archive.CLASSES), '')
        data.loc[data.dataset.eq(dataset) & data.task.eq(task), 'contextual_wider'] = truth.to_numpy()
        if dataset == 'zuco':
            sent = pd.read_csv(ROOT / 'annotations/source_sentence_ratings.csv', keep_default_na=False)
            sent = sent.loc[sent.task == task].set_index('sentence_key').source_sentence_class
            rated = part.sentence_key.map(sent)
        else:
            if not native.is_file():
                continue
            labels = pd.read_csv(native, keep_default_na=False)
            keys = ['sentence_id_teco', 'sentence_key']
            source = labels[keys + ['original_sentence_label']].drop_duplicates()
            if source.duplicated(keys).any():
                raise ValueError('Conflicting TeCo source sentence ratings')
            source['sentence_id_teco'] = source['sentence_id_teco'].astype(str)
            numeric = pd.to_numeric(source.set_index(keys).original_sentence_label, errors='coerce')
            lookup = numeric.map({-1: 'negative', 0: 'neutral', 1: 'positive'})
            rated = pd.Series(lookup.reindex(pd.MultiIndex.from_frame(
                part[keys].astype(str))).to_numpy(), index=part.index)
        sentence_labels = rated.where(valid & part.grammatical_class.eq('content') & rated.isin(archive.CLASSES), '')
        data.loc[data.dataset.eq(dataset) & data.task.eq(task), 'source_sentence'] = sentence_labels.to_numpy()
    return data


def word_properties(meta):
    identity = meta.word_identity
    # Readers can have different tokens at the same archived word index.
    # Count each observed spelling once per source occurrence.
    key = ['dataset', 'word_identity']
    tokens = meta.loc[identity.ne('')].drop_duplicates([*key, 'sentence_key', 'word_index'])
    frequency = tokens.groupby(key).size().reindex(pd.MultiIndex.from_frame(meta[key])).to_numpy(float)
    empty = pd.Series(np.nan, index=meta.index)
    length = pd.to_numeric(meta.get('word_length', empty), errors='coerce')
    native_length = meta.word.astype('string').fillna('').str.len().astype(float)
    length = length.where(np.isfinite(length) & length.gt(0)).fillna(native_length.where(native_length.gt(0)))
    position = pd.to_numeric(meta.get('relative_word_position', empty), errors='coerce')
    ordinal = pd.to_numeric(meta.get('word_position_ordinal', empty), errors='coerce')
    sentence_length = pd.to_numeric(meta.get('sentence_length', empty), errors='coerce')
    fallback = ordinal.div((sentence_length - 1).clip(lower=1))
    fallback = fallback.where(ordinal.ge(0) & ordinal.lt(sentence_length))
    position = position.where(position.between(0, 1)).fillna(fallback)
    return np.column_stack((np.ones(len(meta)), length, np.log1p(frequency), position))


def load_inputs(thesis, out, initialize=False, exact_windows=False):
    folder = out / 'inputs'
    path = folder / 'features.npz'
    events = folder / 'events.csv.gz'
    stamp = folder / 'complete.json'
    if initialize and not stamp.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        prepared = thesis / baseline.RESULTS / 'teco_task23_preparation'
        needed = [prepared / k for k in ('feature_manifest.json', 'annotations_reviewed_v2.csv')]
        if all(k.is_file() for k in needed):
            m, x, pre, revised, sources, ignored = original.load(thesis)
        else:
            print('Optional TeCo tasks 2/3 cache or revised labels missing. Loading Task 1 and SR only.', flush=True)
            m, x, pre, sources = original.old.load_cached(thesis)
            m['tokenization_key'] = ''
            revised = pd.DataFrame(columns=[*original.KEYS, 'annotation_status', 'lexical_context_agreement_class'])
            ignored = pd.DataFrame()
        label_data, provenance = baseline.label_sources(thesis, m, revised, sentiment_only=True)
        m = contextual_and_sentence(thesis, m)
        m['word_index'] = pd.to_numeric(m.word_index).astype(int)
        m['word_identity'] = m.word.fillna('').map(ling.normalize)
        for label in baseline.SENTIMENT:
            m[label] = label_data[label].fillna('')
        nuisance = word_properties(m)
        missing = (~np.isfinite(nuisance[:, 1:])).sum(axis=0)
        print(f'Word properties still missing after recovery: length {missing[0]}, '
              f'log frequency {missing[1]}, position {missing[2]}. '
              'Only the residualized variant uses these properties.', flush=True)
        fields = ['dataset', 'task', 'subject', 'event_id', 'sentence_position', 'sentence_key', 'word_index',
                  'word', 'word_identity', 'onset_sample_sentence_0based', 'signal_sha256', 'epoch_file',
                  'epoch_row', 'lexical_class', 'contextual_word_class', *baseline.SENTIMENT,
                  'contextual_wider', 'source_sentence']
        m[fields].to_csv(events, index=False, compression='gzip')
        atomic_npz(path, post=x, pre=pre, nuisance=nuisance)
        ignored.to_csv(folder / 'excluded_voltage.csv', index=False)
        write_json(stamp, dict(events=file_digest(events), arrays=file_digest(path), sources=sources, labels=provenance))
    if not stamp.is_file():
        raise FileNotFoundError('Run the Prepare inputs cell before starting an experiment')
    proof = json.loads(stamp.read_text())
    if proof['events'] != file_digest(events) or proof['arrays'] != file_digest(path):
        raise ValueError('Prepared sentiment inputs changed or are incomplete')
    m = pd.read_csv(events, keep_default_na=False)
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    if exact_windows:
        prepare_windows(thesis, out, m)
    for dataset, task in TASK1.items():
        windows = folder / f'{dataset}_{task}_windows.npz'
        if not windows.is_file():
            continue
        with np.load(windows, allow_pickle=False) as saved:
            pos = pd.Index(m.event_id).get_indexer(saved['event_id'].astype(str))
            if (pos < 0).any() or len(np.unique(pos)) != len(pos):
                raise ValueError(f'{windows}: archived EEG rows do not match prepared trials')
            for name in EXTRA_FEATURES:
                vals = saved[name]
                if name not in arrays:
                    arrays[name] = np.full((len(m), vals.shape[1]), np.nan, dtype=np.float32)
                if arrays[name].shape[1] == vals.shape[1]:
                    arrays[name][pos] = vals
                else:
                    # Whole-head sensor vectors have different native sizes.
                    wide = max(arrays[name].shape[1], vals.shape[1])
                    merged = np.full((len(m), wide), np.nan, dtype=np.float32)
                    merged[:, :arrays[name].shape[1]] = arrays[name]
                    merged[pos] = 0
                    merged[pos, :vals.shape[1]] = vals
                    # Zero pads unused native ZuCo fields consistently in the
                    # other dataset; no sensor positions are cross-mapped.
                    mask = np.isfinite(merged[:, 0])
                    merged[mask] = np.nan_to_num(merged[mask])
                    arrays[name] = merged
    return m, arrays


def window_values(samples, regions):
    features = {}
    for start, stop in WINDOWS:
        eeg = samples[:, :, (TIMES_MS >= start) & (TIMES_MS <= stop)].astype(np.float32).mean(axis=2)
        key = f'window_{start}_{stop}'
        features[key] = np.column_stack([eeg[:, regions == r].mean(axis=1) for r in archive.REGIONS])
        if start == 224:
            features[key + '_whole_head'] = eeg
            features[key + '_central'] = eeg[:, regions == 'central']
    return features


def reader_windows(root, selected, montage):
    state = json.loads((root / 'checkpoint.json').read_text())
    if state['status'] != 'completed':
        raise ValueError(f'Incomplete archive checkpoint: {root}')
    checksums = {path: sha for block in state['blocks'] for path, sha in block['checksums'].items()}
    parts = []
    for relative, metadata in selected.groupby('epoch_file', sort=False):
        path = archive.strict_path(root, relative)
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != checksums[relative]:
            raise ValueError(f'Changed epoch shard: {path}')
        with np.load(BytesIO(blob), allow_pickle=False) as source:
            pos = metadata.epoch_row.astype(int).to_numpy()
            if (source['event_id'][pos].astype(str).tolist() != metadata.event_id.tolist()
                    or source['channel_names'].astype(str).tolist() != montage.channel.tolist()
                    or not np.array_equal(source['times_ms'], TIMES_MS)):
                raise ValueError('Archived EEG row, montage or time grid differs')
            samples = source['eeg_uV'][pos]
            hashes = [hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in samples]
            if hashes != metadata.signal_sha256.tolist():
                raise ValueError('Archived window input signal checksum failed')
            parts.append(dict(event_id=metadata.event_id.to_numpy(str), **window_values(samples, montage.region.to_numpy())))
    if not parts:
        raise ValueError(f'No archived epochs for {root}')
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def prepare_windows(thesis, out, meta):
    root = thesis / baseline.RESULTS / 'trial_archive_125hz'
    folder = out / 'inputs'
    for dataset, task in TASK1.items():
        target = folder / f'{dataset}_{task}_windows.npz'
        if target.is_file():
            continue
        montage = pd.read_csv(root / f'{dataset}_channel_regions.csv', keep_default_na=False)
        if 'channel' not in montage:
            montage = montage.rename(columns={'labels': 'channel'})
        selected = meta.loc[meta.dataset.eq(dataset) & meta.task.eq(task)
                            & meta.sentiment_three_class.isin(archive.CLASSES)]
        paths = []
        for reader, part in selected.groupby('subject', sort=True):
            reader_root = root / dataset / 'readers' / task / reader
            reader_out = folder / 'windows' / dataset / f'{reader}.npz'
            if not reader_out.is_file():
                print(f'WINDOWS {dataset}/{task}/{reader}: {len(part)} saved epochs', flush=True)
                values = reader_windows(reader_root, part, montage)
                atomic_npz(reader_out, **values)
            paths.append(reader_out)
        pieces = []
        for path in paths:
            with np.load(path, allow_pickle=False) as saved:
                pieces.append({key: saved[key] for key in saved.files})
        if not pieces:
            raise ValueError(f'No saved sentiment epochs for exact windows in {dataset}/{task}')
        atomic_npz(target, **{key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]})


def refixation_cache(source, cohort, regions, target):
    if target.is_file():
        return
    with source.open('rb') as stream:
        raw_recording = pickle.load(stream)
    relevant = {int(k): v for k, v in cohort.groupby('sentence_position', sort=False)}
    events, post, pre = [], [], []
    for position, key in enumerate(list(raw_recording)):
        trial = raw_recording.pop(key)
        if position not in relevant:
            continue
        raw = orient_native(trial.get('raw_data'))
        if raw is None or not np.isfinite(raw).all():
            continue
        filtered = None
        seen = set(relevant[position].onset_sample_sentence_0based.astype(int))
        for row in relevant[position].itertuples(index=False):
            if hashlib.sha256(str(trial['persian_sentence']).encode()).hexdigest()[:24] != row.sentence_key:
                raise ValueError(f'{source}: native sentence does not match archived words')
            words = trial['word']
            word = words.get(row.word_index, words.get(str(row.word_index)))
            if word is None or str(word['content']).strip() != str(row.word).strip():
                raise ValueError(f'{source}: native re-fixation word does not match archived word')
            fixations = word.get('rawEEG')
            if isinstance(fixations, np.ndarray) and fixations.dtype == object:
                fixations = list(fixations.flat)
            if not isinstance(fixations, (tuple, list)):
                continue
            for slot, segment in enumerate(fixations[1:], start=2):
                onset, _ = locate(raw, orient_native(segment))
                if onset is None or onset in seen:
                    continue
                if filtered is None:
                    filtered = preprocess40(raw, NATIVE_HZ)
                epoch, _, _ = make_epoch(filtered, onset, NATIVE_HZ)
                if epoch is None or np.abs(epoch).max() > 100:
                    continue
                values, controls = archive.feature_blocks(epoch[None], TIMES_MS, regions)
                seen.add(onset)
                events.append((row.event_id, str(onset), str(slot), digest(np.ascontiguousarray(epoch).tobytes())))
                post.append(values[0])
                pre.append(controls[0])
    atomic_npz(target, events=np.asarray(events, dtype=str).reshape(-1, 4),
               post=np.asarray(post, dtype=np.float32).reshape(-1, 48),
               pre=np.asarray(pre, dtype=np.float32).reshape(-1, 12))


def with_refixations(study, thesis, out, meta):
    raws, _ = find_raw_files(thesis / 'Data')
    frame = pd.read_csv(thesis / baseline.RESULTS / 'trial_archive_125hz/teco_channel_regions.csv')
    extra, post, pre = [], [], []
    missing = sorted(set(study.meta.subject) - set(raws))
    if missing:
        raise FileNotFoundError(f'Native TeCo task 1 pickles needed for all fixations: {", ".join(missing)}')
    eligible = meta.loc[meta.dataset.eq('teco') & meta.task.eq('task1')
                        & (meta.sentiment_binary.isin(archive.CLASSES)
                           | meta.sentiment_three_class.isin(archive.CLASSES))]
    for reader, part in eligible.groupby('subject'):
        if reader not in raws:
            continue
        identity = digest([part.event_id.tolist(), str(raws[reader]), raws[reader].stat().st_size,
                           raws[reader].stat().st_mtime_ns])[:16]
        path = out / 'inputs/refixations' / f'{reader}_{identity}.npz'
        if not path.is_file():
            print(f'REFIXATIONS {reader}: native TeCo task 1', flush=True)
            refixation_cache(raws[reader], part, frame.region.to_numpy(), path)
        with np.load(path, allow_pickle=False) as data:
            ev = data['events']
            idx = pd.Index(study.meta.event_id).get_indexer(ev[:, 0])
            include = idx >= 0
            ev, idx = ev[include], idx[include]
            rows = study.meta.iloc[idx].copy()
            rows['parent_event'] = ev[:, 0]
            rows['event_id'] = [digest([event, onset, slot])[:32] for event, onset, slot, _ in ev]
            rows['onset_sample_sentence_0based'] = ev[:, 1].astype(int)
            rows['signal_sha256'] = ev[:, 3]
            extra.append((rows, idx))
            post.append(data['post'][include])
            pre.append(data['pre'][include])
    base = study.meta.assign(parent_event=study.meta.event_id)
    if not any(len(rows) for rows, _ in extra):
        raise ValueError('No valid later fixations were recovered')
    m = pd.concat([base, *[x[0] for x in extra]], ignore_index=True)
    duplicated = m.signal_sha256.ne('') & m.signal_sha256.duplicated(keep=False)
    # Keep the original cohort, even if an additional fixation duplicates a
    # waveform. Only newly recovered ambiguous/duplicated events are dropped.
    valid = np.flatnonzero(
        (np.arange(len(m)) < len(base)) | ~duplicated.to_numpy())
    indices = np.concatenate([idx for _, idx in extra])
    x = model.regional_inputs(np.concatenate([study.x['regional_bins'], *post]),
                              np.concatenate([study.x['pre_control'], *pre]))
    extended = Study(m, np.concatenate([study.y, study.y[indices]]), study.classes, x,
                     np.concatenate([study.nuisance, study.nuisance[indices]]))
    return extended.take(valid)
