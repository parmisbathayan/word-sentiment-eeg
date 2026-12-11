"""Raw TeCo and ZuCo reading sentences with aligned lists of fixation slots."""
import hashlib
import json
import pickle
import unicodedata

import numpy as np
import pandas as pd

from .common import digest, file_digest, sentence_key
from .erp import _hdf_fixations, _v5_fixations
from .raw_export import orient
from .teco import canonical_reader, find_raw_files, first_fixation, orient_native
from .teco_erp import READERS, groups_for_label, is_control, load_labels

TASKS = ('task1', 'task2', 'task3')
EXTRA_KEYS = ('task', 'sentence_key', 'tokenization_key', 'word_index', 'word')
SOURCE_SHA = 'c4c37bc551b8deed9f4accf2f49f1648281916d0dc89538d800f5f3e1256fe84'
LABEL_SHA = 'df7b84241c5a1ef8e0f2551e5bc51d6b3280aa3686d75024548df4473046ab5f'


def key_text(value):
    text = unicodedata.normalize('NFKC', value).casefold().translate(str.maketrans('يك', 'یک'))
    return ''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c
                   for c in text if c.isdecimal() or unicodedata.category(c).startswith('L'))


def teco_files(thesis, tasks):
    data = thesis / 'Data'
    native, _ = find_raw_files(data)
    files = {}
    manifest = None
    if set(tasks) - {'task1'}:
        path = thesis / 'gpt uploaded files/word_sentiment_eeg/teco_task23_source_manifest.json'
        if file_digest(path) != SOURCE_SHA:
            raise ValueError(f'Unexpected native source manifest: {path}')
        manifest = json.loads(path.read_text())
    for task in tasks:
        files[task] = dict(native) if task == 'task1' else {}
        if task != 'task1':
            for rec in manifest[task]['recordings']:
                folder = rec['folder']
                path = data / 'teco_pickles_tasks2_3' / task / folder / f'{task}.pickle'
                if path.stat().st_size != rec['bytes']:
                    raise ValueError(f'Size differs from prepared source: {path}')
                reader = canonical_reader(folder)
                if reader in files[task]:
                    raise ValueError(f'Duplicate {task}/{reader}')
                files[task][reader] = path
        if set(files[task]) != set(READERS):
            raise ValueError(f'{task}: missing native recordings for {sorted(set(READERS) - set(files[task]))}')
    return files


def teco_labels(thesis, results, tasks):
    tables = {}
    if 'task1' in tasks:
        private = thesis / 'gpt uploaded files/word_sentiment_eeg/teco/word_labels.csv'
        archived = results / 'teco_v1_word_erp_compact/word_labels.csv'
        source = private if private.is_file() else archived
        _, lookup = load_labels(source)
        tables['task1'] = (file_digest(source), lookup)
    if set(tasks) - {'task1'}:
        source = results / 'teco_task23_preparation/annotations_reviewed_v2.csv'
        if file_digest(source) != LABEL_SHA:
            raise ValueError(f'Revised Task 2/3 labels missing or changed: {source}')
        table = pd.read_csv(source, keep_default_na=False)
        if table.duplicated(list(EXTRA_KEYS[:-1])).any():
            raise ValueError('Revised Task 2/3 labels have duplicate occurrence IDs')
        for task in set(tasks) - {'task1'}:
            rows = table[table.task == task]
            tables[task] = (LABEL_SHA, {tuple(getattr(r, k) for k in EXTRA_KEYS): r
                                       for r in rows.itertuples(index=False)})
    return tables


def extra_groups(row):
    if is_control(row.is_control):
        return ()
    cls = row.lexical_context_agreement_class
    if cls not in ('negative', 'neutral', 'positive'):
        return ()
    groups = (cls,)
    if cls == 'neutral' and row.sentence_context_class == 'neutral':
        groups += ('neutral_in_neutral_sentence',)
    return groups


def _list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.reshape(-1))
    return [value]


def teco_sentences(path, task, lookup=None):
    with path.open('rb') as source:
        data = pickle.load(source)
        if source.read(1):
            raise ValueError(f'Unexpected trailing bytes in {path}')
    if not isinstance(data, dict) or not data:
        raise ValueError(f'Expected native TeCo reading dictionary: {path}')
    for position, key in enumerate(list(data)):
        trial = data.pop(key)
        if not isinstance(trial, dict) or not isinstance(trial.get('word'), dict):
            continue
        raw = orient_native(trial.get('raw_data'))
        text = trial.get('persian_sentence', '')
        folded_text = key_text(text)
        if not folded_text:
            continue
        words = sorted((int(k), w) for k, w in trial['word'].items())
        sent_group = digest(folded_text)[:24]
        if task == 'task1':
            sent_key = hashlib.sha256(text.encode()).hexdigest()[:24]
            tokenization = None
        else:
            sent_key = sent_group
            tokenization = digest([[i, w['content']] for i, w in words])[:24]
        pairs, labels, candidates = [], [], []
        for i, word in words:
            eegs = [orient_native(x) for x in _list(word.get('rawEEG'))]
            pairs.append((eegs, _list(word.get('rawET'))))
            segment, _ = first_fixation(word)
            candidates.append(segment is not None)
            if lookup is None:
                continue
            identity = ((int(trial['sentenceId']), sent_key, i, str(word['content']).strip()) if task == 'task1'
                        else (task, sent_key, tokenization, i, str(word['content'])))
            row = lookup.get(identity)
            # Keep missing joins explicit. Even these sentences can inform the
            # gaze model, which ignores sentiment entirely.
            labels.append(None if row is None else
                          groups_for_label(row)[0] if task == 'task1' else extra_groups(row))
        yield position, sent_group, raw, pairs, candidates, labels


def _hdf_et(handle, ref):
    import h5py
    if not ref:
        return [None]
    obj = handle[ref]
    if not isinstance(obj, h5py.Dataset) or obj.attrs.get('MATLAB_empty', 0):
        return [None]
    if h5py.check_dtype(ref=obj.dtype) is not None:
        return [value for child in np.asarray(obj).reshape(-1) for value in _hdf_et(handle, child)]
    return [np.asarray(obj).T]


def _v5_et(value):
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [et for child in value.reshape(-1) for et in _v5_et(child)]
    return [value]


def zuco_sentences(path):
    import h5py
    if h5py.is_hdf5(path):
        with h5py.File(path, 'r') as handle:
            data = handle['sentenceData']
            wordrefs = np.asarray(data['word']).reshape(-1)
            rawrefs = np.asarray(data['rawData']).reshape(-1)
            for pos, (wr, rr) in enumerate(zip(wordrefs, rawrefs, strict=True)):
                if not wr or not rr or not isinstance(handle[wr], h5py.Group):
                    continue
                group = handle[wr]
                if 'content' not in group:
                    continue
                words = [''.join(chr(int(c)) for c in np.asarray(handle[r]).reshape(-1) if int(c) > 0)
                         for r in np.asarray(group['content']).reshape(-1)]
                raw = orient(np.asarray(handle[rr]), from_hdf5=True)
                eeg = [_hdf_fixations(handle, r) for r in np.asarray(group['rawEEG']).reshape(-1)]
                et = ([_hdf_et(handle, r) for r in np.asarray(group['rawET']).reshape(-1)]
                      if 'rawET' in group else [[None] for _ in words])
                if len(words) != len(eeg) or len(words) != len(et):
                    raise ValueError(f'Unequal word and fixation arrays: {path}/{pos}')
                yield pos, sentence_key(words), raw, list(zip(eeg, et)), [True] * len(words), []
        return
    from scipy.io import loadmat
    data = loadmat(path, struct_as_record=False, squeeze_me=True, variable_names=['sentenceData'])
    for pos, sent in enumerate(np.atleast_1d(data['sentenceData'])):
        words = list(np.atleast_1d(getattr(sent, 'word', [])))
        if not words or not hasattr(words[0], 'content'):
            continue
        pairs = [(_v5_fixations(getattr(word, 'rawEEG', None)),
                  _v5_et(getattr(word, 'rawET', None))) for word in words]
        yield pos, sentence_key([str(word.content).strip() for word in words]), orient(sent.rawData), pairs, [True] * len(words), []
