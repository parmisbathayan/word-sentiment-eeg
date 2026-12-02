"""Validate TeCo Task 2/3 readings and extract small, label-independent EEG caches."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyze_trial_archive as original
from run_teco_erp import load_montage
from word_sentiment_eeg.common import atomic_npz, digest, file_digest, write_json
from word_sentiment_eeg.erp import locate
from word_sentiment_eeg.teco import NATIVE_HZ, canonical_reader, first_fixation, orient_native
from word_sentiment_eeg.three_level_erp import preprocess40
from word_sentiment_eeg.trial_archive import TIMES_MS, make_epoch, word_identity

TASKS = {'task2': 160, 'task3': 285}
SOURCE_SHA = 'c4c37bc551b8deed9f4accf2f49f1648281916d0dc89538d800f5f3e1256fe84'
READING = {'task2': 'total_nr_', 'task3': 'total_tsr_ra_'}
WINDOWS = ((224, 280), (224, 304))
ROOT_NAME = 'teco_task23_preparation'
LABEL_KEYS = ['task', 'sentence_key', 'tokenization_key', 'word_index']
LABELS = ['lexical_class', 'contextual_word_class', 'sentence_context_class']
LABEL_VALUES = {'negative', 'neutral', 'positive', 'mixed', 'uncertain'}
SCHEMA = dict(version=1, native_hz=NATIVE_HZ, sample_rate_source='TeCo recording documentation',
              epoch_ms=[-200, 800], filter_hz=40, output_hz=125, scalp_windows_ms=WINDOWS,
              amplitude_units='Native values assumed µV, as in the Task 1 archive',
              regional_features=original.FEATURE_SPEC, montage_sha256=file_digest(ROOT/'assets/teco_montage.txt'))


def key_text(value):
    """Ignore presentation punctuation/formatting but require the same letters in order."""
    text = unicodedata.normalize('NFKC', value).casefold().translate(str.maketrans('يك', 'یک'))
    result = []
    for char in text:
        if char.isdecimal():
            result.append(str(unicodedata.decimal(char)))
        elif unicodedata.category(char).startswith('L'):
            result.append(char)
    return ''.join(result)


def source_plan(thesis, manifest_path):
    if file_digest(manifest_path) != SOURCE_SHA:
        raise ValueError('The staged source manifest has a different checksum.')
    manifest = json.loads(manifest_path.read_text())
    my_drive = thesis.parent
    data = thesis/'Data'
    schedule = {}
    for task, count in TASKS.items():
        number = task[-1]
        expected = manifest[task]
        roots = [data/f'sentences_task{number}', my_drive/f'sentences_task{number}',
                 manifest_path.parent/'teco_task23_sentence_sources']
        books = next((folder for folder in roots
                      if all((folder/item['file']).is_file() for item in expected['workbooks'])), None)
        if books is None:
            raise FileNotFoundError(f'{task} source workbooks were not found in {roots}')
        catalog = {}
        for item in expected['workbooks']:
            path = books/item['file']
            if file_digest(path) != item['sha256']:
                raise ValueError(f'Workbook checksum mismatch: {path}')
            if not path.name.startswith(READING[task]):
                continue  # Task 2 comprehension workbook is intentionally outside the reading roster.
            with path.open('rb') as source:
                book = load_workbook(source, read_only=True, data_only=True)
                rows = iter(book.active.values)
                cols = list(next(rows))
                for values in rows:
                    row = dict(zip(cols, values))
                    presentation = int(row['id'])
                    persian, english = str(row['sentence_per']), str(row['sentence'])
                    if presentation in catalog or pd.isna(row['sentence_per']) or pd.isna(row['sentence']):
                        raise ValueError(f'Duplicate or missing text row: {path} id {presentation}')
                    catalog[presentation] = dict(persian=persian, english=english,
                                                 control=str(row.get('control') or '') == 'CONTROL',
                                                 stimulus_type=str(row.get('type') or row.get('control') or ''))
                book.close()
        if set(catalog) != set(range(1, count+1)):
            raise ValueError(f'{task}: workbook presentation IDs differ from the expected roster')
        recordings = []
        for entry in expected['recordings']:
            reader = canonical_reader(entry['folder'])
            path = data/'teco_pickles_tasks2_3'/task/entry['folder']/f'{task}.pickle'
            if path.stat().st_size != entry['bytes']:
                raise ValueError(f'Recording size mismatch: {path}')
            recordings.append((reader, path, entry['bytes']))
        if len(recordings) != 12 or len({row[0] for row in recordings}) != 12:
            raise ValueError(f'{task}: expected 12 distinct reader files')
        schedule[task] = (catalog, recordings)
        print(f'VERIFIED INPUTS {task}: {len(catalog)} reading presentations, {len(recordings)} recording sizes', flush=True)
    return schedule


def match_trial(trial, catalog):
    if not isinstance(trial, dict):
        return None, 'invalid_trial_container'
    presentation = trial.get('sentenceId')
    if not isinstance(presentation, (int, np.integer)) or presentation not in catalog:
        return None, 'presentation_id_missing_from_catalog'
    book = catalog[int(presentation)]
    for native_key, book_key in [('persian_sentence','persian'), ('english_sentence','english')]:
        text = trial.get(native_key)
        if not isinstance(text, str) or not key_text(text) or key_text(text) != key_text(book[book_key]):
            return None, f'{book_key}_text_mismatch'
    words = trial.get('word')
    if not isinstance(words, dict) or not words:
        return None, 'missing_word_container'
    try:
        words = sorted((int(index), word) for index, word in words.items())
    except (ValueError, TypeError):
        return None, 'invalid_word_positions'
    if len({index for index, _ in words}) != len(words) or any(
            not isinstance(word, dict) or not isinstance(word.get('content'), str)
            or not word['content'].strip() for _, word in words):
        return None, 'invalid_native_tokens'
    text = trial['persian_sentence']
    if ''.join(key_text(word['content']) for _, word in words) != key_text(text):
        return None, 'word_sequence_disagrees_with_persian_text'
    sentence_key = digest(key_text(text))[:24]
    tokenization = digest([[index, word['content']] for index, word in words])[:24]
    return (int(presentation), book, sentence_key, tokenization, words), 'matched'


def stage(path, dest, size):
    hash_object = hashlib.sha256()
    copied = 0
    next_notice = 0
    with path.open('rb') as source, dest.open('wb') as local:
        while (block := source.read(8*1024**2)):
            local.write(block)
            hash_object.update(block)
            copied += len(block)
            if copied >= next_notice:
                print(f'STAGED {copied/1e9:.2f}/{size/1e9:.2f} GB from Drive', flush=True)
                next_notice += 1_000_000_000
    if copied != size:
        raise ValueError(f'Transfer size mismatch: {path}')
    return hash_object.hexdigest()


def reader_cache(out, task, reader, path, size, catalog, montage, save_full_epochs=False):
    folder = out/'features'/'teco'/task/reader
    signature = digest(dict(schema=SCHEMA, catalog=catalog, source_name=path.parent.name, bytes=size,
                            save_full_epochs=save_full_epochs,
                            extractor_sha256=file_digest(Path(__file__))))
    marker = folder/'manifest.json'
    if marker.is_file():
        existing = json.loads(marker.read_text())
        if existing['signature'] != signature or any(file_digest(folder/name) != sha
                                                      for name, sha in existing['checksums'].items()):
            raise ValueError(f'Existing cache incompatible or damaged: {folder}')
        print(f'KEEP COMPLETED {task}/{reader}: {existing["epochs"]} epochs', flush=True)
        return existing

    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='teco-reading-') as scratch:
        local = Path(scratch)/path.name
        source_sha = stage(path, local, size)
        print(f'READING {task}/{reader} native recording', flush=True)
        with local.open('rb') as stream:
            # Load only the 24 known recordings supplied by the project owner.
            recording = pickle.load(stream)
            if stream.read(1):
                raise ValueError('Unexpected trailing bytes after native pickle')
    if not isinstance(recording, dict) or not recording:
        raise ValueError(f'{task}/{reader}: expected a nonempty native trial dictionary')

    trials, events, post, pre, scalp, ids = [], [], [], [], [], []
    full_epochs = []
    presentations = set()
    regions = montage.region.to_numpy()
    masks = [(TIMES_MS >= start) & (TIMES_MS < end) for start, end in WINDOWS]
    for position, native_key in enumerate(list(recording)):
        trial = recording.pop(native_key)
        matched, state = match_trial(trial, catalog)
        trial_log = dict(position=position, presentation=trial.get('sentenceId','') if isinstance(trial,dict) else '',
                         status=state)
        trials.append(trial_log)
        if matched is None:
            continue
        presentation, source, sentence_key, tokenization, words = matched
        if presentation in presentations:
            raise ValueError(f'{task}/{reader}: repeated presentation ID {presentation}')
        presentations.add(presentation)
        raw = orient_native(trial.get('raw_data'))
        reading_ok = raw is not None and raw.shape[1] >= 3 and np.isfinite(raw).all()
        trial_log['reading_eeg'] = 'usable' if reading_ok else 'invalid_or_missing'
        if position % 20 == 0:
            print(f'{task}/{reader}: source trial {position+1}/{len(trials)+len(recording)}',
                  flush=True)
        filtered = None
        for ordinal, (word_index, word) in enumerate(words):
            token = word['content']
            event_id = digest([task, reader, position, presentation, word_index])[:32]
            row = dict(dataset='teco', task=task, subject=reader, event_id=event_id,
                       sentence_position=position, presentation=presentation, sentence_id_teco=presentation,
                       sentence_key=sentence_key, tokenization_key=tokenization, word_index=word_index, word=token,
                       word_position_ordinal=ordinal, word_identity=word_identity(token),
                       relative_word_position=ordinal/max(len(words)-1,1), word_length=len(token),
                       sentence_length=len(words), is_control=source['control'], stimulus_type=source['stimulus_type'],
                       status='invalid_or_missing_reading_eeg', first_fixation_duration_ms='',
                       onset_sample_sentence_0based='', onset_method='', amplitude_over_100_uV='',
                       signal_sha256='')
            events.append(row)
            if not reading_ok:
                continue
            segment, state = first_fixation(word)
            row['status'] = state
            if segment is None:
                continue
            row['first_fixation_duration_ms'] = (segment.shape[1]-1)*1000/NATIVE_HZ
            onset, method = locate(raw, segment)
            row.update(status=method, onset_method=method)
            if onset is None:
                continue
            row['onset_sample_sentence_0based'] = onset
            if filtered is None:
                try:
                    filtered = preprocess40(raw, NATIVE_HZ)
                except ValueError:
                    filtered = False
            if filtered is False:
                row['status'] = 'reading_eeg_too_short_for_filter'
                continue
            epoch, _, state = make_epoch(filtered, onset, NATIVE_HZ)
            row['status'] = state
            if epoch is None:
                continue
            x, b = original.feature_blocks(epoch[None], TIMES_MS, regions)
            post.append(x[0])
            pre.append(b[0])
            scalp.append(np.stack([epoch[:, mask].mean(axis=1) for mask in masks]))
            if save_full_epochs:
                full_epochs.append(epoch)
            ids.append(event_id)
            start, stop = onset-int(.2*NATIVE_HZ), onset+int(.8*NATIVE_HZ)+1
            native_epoch = filtered[:, start:stop]
            bound = np.abs(native_epoch-native_epoch[:, :int(.2*NATIVE_HZ)].mean(axis=1, keepdims=True)).max()
            row['amplitude_over_100_uV'] = float(bound) > 100
            row['signal_sha256'] = hashlib.sha256(epoch.tobytes()).hexdigest()
    if not ids:
        raise ValueError(f'{task}/{reader}: no validated fixation epochs. Inspect the recording before using it.')
    frame = pd.DataFrame(events)
    valid = frame.status.eq('archived')
    if frame.event_id.duplicated().any() or frame.loc[valid,'event_id'].tolist() != ids:
        raise ValueError('Saved EEG features do not align with the word event roster')
    frame['next_word_first_fixation_ms'] = np.nan
    for _, group in frame.loc[frame.onset_sample_sentence_0based.ne('')].groupby('sentence_position'):
        onsets = group.onset_sample_sentence_0based.astype(int)
        distinct = sorted(onsets.unique())
        delays = {a:(b-a)*1000/NATIVE_HZ for a,b in zip(distinct,distinct[1:])}
        frame.loc[group.index,'next_word_first_fixation_ms'] = onsets.map(delays)
    frame.to_csv(folder/'word_audit.csv.gz', index=False, compression='gzip')
    frame.loc[valid].to_csv(folder/'events.csv.gz', index=False, compression='gzip')
    pd.DataFrame(trials).to_csv(folder/'reading_audit.csv', index=False)
    atomic_npz(folder/'features.npz', post=np.asarray(post,dtype=np.float32), pre=np.asarray(pre,dtype=np.float32),
               scalp_means=np.asarray(scalp,dtype=np.float32), scalp_windows_ms=np.asarray(WINDOWS),
               channel_names=montage.channel.to_numpy(dtype=str), event_id=np.asarray(ids))
    files = ['word_audit.csv.gz','events.csv.gz','reading_audit.csv','features.npz']
    if save_full_epochs:
        # A single compressed archive per reader. Rows use exactly the same
        # ordered event IDs as the compact features and the accepted event CSV.
        print(f'SAVING FULL EPOCHS {task}/{reader}: {len(ids)} trials', flush=True)
        full = np.asarray(full_epochs, dtype=np.float32)
        if full.shape != (len(ids), len(montage), len(TIMES_MS)):
            raise ValueError('Full epoch array differs from the accepted event roster')
        atomic_npz(folder/'epochs.npz', eeg_uV=full, times_ms=TIMES_MS,
                   channel_names=montage.channel.to_numpy(dtype=str), event_id=np.asarray(ids))
        files.append('epochs.npz')
    record = dict(task=task, reader=reader, signature=signature, source_sha256=source_sha,
                  reading_trials=len(trials), validated_text_trials=len(presentations), epochs=len(ids),
                  reading_outcomes=dict(Counter(row['status'] for row in trials)),
                  word_outcomes=dict(Counter(frame.status)), full_epochs_saved=save_full_epochs,
                  saved_bytes=sum((folder/name).stat().st_size for name in files),
                  checksums={name:file_digest(folder/name) for name in files})
    write_json(marker, record)
    print(f'COMPLETE {task}/{reader}: {len(ids)} valid fixation epochs', flush=True)
    return record


def finish(out, schedule, reviewed):
    manifests, frames = [], []
    for task, (catalog, sources) in schedule.items():
        for subject, _, _ in sources:
            folder = out/'features'/'teco'/task/subject
            state = json.loads((folder/'manifest.json').read_text())
            manifests.append(state)
            frame = pd.read_csv(folder/'word_audit.csv.gz', keep_default_na=False,
                                dtype={'sentence_key':str,'tokenization_key':str,'word':str})
            frame['sentence'] = frame.presentation.map({k:v['persian'] for k,v in catalog.items()})
            frames.append(frame[[*LABEL_KEYS, 'presentation', 'word', 'sentence']])
    words = pd.concat(frames, ignore_index=True).drop_duplicates()
    # The same Persian text can be presented more than once. Review a tokenization once per task.
    inventory = words.drop(columns='presentation').drop_duplicates(LABEL_KEYS).sort_values(LABEL_KEYS).reset_index(drop=True)
    for name in LABELS:
        inventory[name] = ''
    inventory['annotation_status'] = 'unreviewed'
    queue = out/'annotation_inventory.csv'
    if not queue.is_file():
        inventory.to_csv(queue, index=False)
    coverage = dict(status='pending_review', available_occurrences=len(inventory), reviewed_occurrences=0)
    if reviewed.is_file():
        labels = pd.read_csv(reviewed, keep_default_na=False,
                             dtype={'sentence_key':str,'tokenization_key':str,'word':str})
        if labels.duplicated(LABEL_KEYS).any():
            raise ValueError('Duplicate contextual annotation keys')
        keys = inventory[LABEL_KEYS+['word']].merge(labels, on=LABEL_KEYS, how='outer', indicator=True,
                                                   validate='one_to_one', suffixes=('_expected',''))
        if keys._merge.eq('right_only').any() or not keys.loc[keys._merge.eq('both'),'word'].eq(
                keys.loc[keys._merge.eq('both'),'word_expected']).all():
            raise ValueError('Annotation includes an unknown native token or the exact text changed')
        accepted = keys.loc[keys._merge.eq('both') & keys.annotation_status.isin(
            ['agent_reviewed_not_human_gold','human_reviewed'])].copy()
        if any(not accepted[name].isin(LABEL_VALUES).all() for name in LABELS):
            raise ValueError('Reviewed rows require an explicit class at all three layers')
        if (accepted.groupby(['task','sentence_key']).sentence_context_class.nunique() > 1).any():
            raise ValueError('Conflicting sentence-context judgments inside the same reading text')
        accepted[[*LABEL_KEYS,'word',*LABELS,'annotation_status']].to_csv(out/'validated_sentiment_labels.csv',index=False)
        coverage.update(status='complete' if len(accepted)==len(inventory) else 'partial_review',
                        reviewed_occurrences=len(accepted), source_sha256=file_digest(reviewed))
    write_json(out/'label_coverage.json', coverage)
    write_json(out/'feature_manifest.json', dict(status='completed', protocol=SCHEMA,
                                                recordings=manifests, label_coverage=coverage))
    pd.DataFrame([{k:m[k] for k in ('task','reader','reading_trials','validated_text_trials','epochs')}
                  for m in manifests]).to_csv(out/'reader_summary.csv',index=False)
    print(f'Saved {len(manifests)} reader caches. Sentiment labels: {coverage["status"]}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thesis-root', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path,
                        help='Optional results folder on the mounted account or shared project Drive.')
    parser.add_argument('--save-full-epochs', action='store_true',
                        help='Also keep all-channel 125 Hz EEG epochs, compressed per reader.')
    parser.add_argument('--mode', choices=['preflight','prepare','labels','reader'], required=True)
    parser.add_argument('--task', choices=list(TASKS))
    parser.add_argument('--reader')
    args = parser.parse_args()
    schedule = source_plan(args.thesis_root, args.source_manifest)
    if args.mode == 'preflight':
        return
    out = args.output_root or args.thesis_root/'Results/word_sentiment_eeg'/ROOT_NAME
    if args.mode == 'reader':
        if args.task is None or args.reader is None:
            parser.error('Reader mode requires task and reader')
        catalog, sources = schedule[args.task]
        reader, path, size = next(row for row in sources if row[0]==args.reader)
        reader_cache(out,args.task,reader,path,size,catalog,load_montage(ROOT/'assets/teco_montage.txt'),
                     save_full_epochs=args.save_full_epochs)
        return
    if args.mode == 'prepare':
        failures = []
        for task, (_, sources) in schedule.items():
            for index, (reader, _, _) in enumerate(sources, 1):
                print(f'PREPARE {task} reader {index}/{len(sources)}: {reader}', flush=True)
                command = [sys.executable, str(Path(__file__)), '--thesis-root', str(args.thesis_root),
                           '--source-manifest', str(args.source_manifest), '--mode','reader',
                           '--output-root',str(out), '--task',task,'--reader',reader]
                if args.save_full_epochs:
                    command.append('--save-full-epochs')
                worker = subprocess.run(command)
                if worker.returncode:
                    failures.append(dict(task=task, reader=reader, exit_code=worker.returncode))
                    print(f'INCOMPLETE {task}/{reader} (exit {worker.returncode}); continuing with other readers.',
                          flush=True)
        write_json(out/'worker_failures.json', failures)
        if failures:
            raise RuntimeError(f'{len(failures)} reader caches incomplete. See {out/"worker_failures.json"}.')
    finish(out,schedule,out/'annotations_reviewed.csv')


if __name__ == '__main__':
    main()
