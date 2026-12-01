"""Match ZuCo's first two stored word fixations to the native sentence EEG."""
from io import BytesIO
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import teco_other_targets as experiment
from word_sentiment_eeg.common import digest, file_digest, sentence_key
from word_sentiment_eeg.erp import iter_sentences, locate
from word_sentiment_eeg.three_level_erp import preprocess40
from word_sentiment_eeg.trial_archive import make_epoch, TIMES_MS

ROOT = Path(__file__).resolve().parents[1]
HZ = 500


def reader_pairs(path, meta, cached_first, regions):
    lookup = {(int(r.sentence_position),int(r.word_index)):i for i,r in meta.iterrows()}
    if len(lookup) != len(meta):
        raise ValueError('Duplicate source word key in ZuCo reader')
    rows, post, pre, audit = [], [], [], []
    for position, words, raw, fixations in iter_sentences(path):
        key = sentence_key(words)
        filtered = None
        for index, segments in enumerate(fixations):
            i = lookup.get((position,index))
            if i is None or len(segments) < 2:
                continue
            event = meta.iloc[i]
            if str(event.word) != str(words[index]).strip() or str(event.sentence_key) != key:
                raise RuntimeError('ZuCo native/cached sentence or word identity mismatch')
            try:
                if raw is None or raw.shape[0] != len(regions) or not np.isfinite(raw).all():
                    raise ValueError('Invalid source sentence EEG')
                first, second = segments[:2]
                if any(s is None or s.shape[0]!=len(regions) for s in (first, second)):
                    raise ValueError('Missing first or second stored segment')
                f, method_first = locate(raw,first)
                s, method_second = locate(raw,second)
                if f is None or s is None:
                    raise ValueError(f'Failed waveform match: {method_first}/{method_second}')
                if f != int(event.onset_sample_sentence_0based) or s < f+first.shape[1]-1:
                    raise ValueError('Stored segment order or archived first onset differs')
                if filtered is None:
                    filtered = preprocess40(raw,HZ)
                epochs = []
                for onset in (f,s):
                    epoch, _, status = make_epoch(filtered,onset,HZ)
                    if epoch is None:raise ValueError(status)
                    epochs.append(epoch)
                x,b = experiment.a.feature_blocks(np.stack(epochs),TIMES_MS,regions)
                if not np.allclose(x[0],cached_first[i],rtol=1e-4,atol=1e-4):
                    raise RuntimeError('Recovered first fixation did not reproduce cached features')
                rows.append(dict(event.to_dict(),pair_id=digest([str(event.event_id),'zuco_first_second'])[:32],
                                 first_onset=f,later_onset=s,native_hz=HZ,
                                 first_duration_ms=(first.shape[1]-1)*1000/HZ,
                                 later_duration_ms=(second.shape[1]-1)*1000/HZ))
                post.append(x)
                pre.append(b)
            except ValueError as error:
                audit.append(dict(event_id=event.event_id,reason=str(error)))
        if (position+1)%25==0:
            print(f'ZuCo fixation source sentence {position+1}, {len(rows)} confirmed pairs',flush=True)
    return (pd.DataFrame(rows),np.asarray(post,np.float32).reshape(-1,2,48),
            np.asarray(pre,np.float32).reshape(-1,2,12),pd.DataFrame(audit))


def prepare(thesis, meta, features, store):
    archive = thesis/'Results/word_sentiment_eeg/trial_archive_125hz'
    montage = pd.read_csv(archive/'zuco_channel_regions.csv')
    regions = montage.region.astype(str).tolist()
    sources = json.loads((ROOT/'configs/zuco1_sources.json').read_text())['files']
    records = {r['subject']:r for r in sources if r['task']=='SR'}
    tables, post, pre, missing = [], [], [], []
    subjects=sorted(meta.subject.unique())
    for number,subject in enumerate(subjects,1):
        print(f'ZUCO FIXATIONS READER {number}/{len(subjects)} {subject}',flush=True)
        prefix = f'cache/{subject}'
        marker = store.root/prefix/'complete.json'
        checkpoint = archive/'zuco/readers/SR'/subject/'checkpoint.json'
        indices = np.flatnonzero(meta.subject.eq(subject))
        rows = meta.iloc[indices].reset_index(drop=True)
        source = records[subject]
        sha = experiment.read(checkpoint)['identity']['source_sha256']
        identity = dict(source_sha256=sha,events_sha256=digest(rows.event_id.tolist()),version=1)
        if marker.is_file():
            saved = experiment.read(marker)
            if saved['identity']!=identity:raise ValueError('Changed fixation source identity')
            for path,checksum in saved['checksums'].items():
                if file_digest(store.root/path)!=checksum:raise ValueError('Corrupt paired checkpoint')
            if not saved['pairs']:
                missing.append(dict(subject=subject,reason='No confirmed in-bounds first/second pairs'))
                continue
            table = pd.read_csv(store.root/prefix/'pairs.csv.gz',keep_default_na=False)
            with np.load(store.root/prefix/'features.npz',allow_pickle=False) as cache:
                x,b = cache['post'],cache['pre']
        else:
            local = thesis/'Data/zuco_og_raw'/source['filename']
            with tempfile.TemporaryDirectory(prefix='matched-zuco-sr-') as tmp:
                if not local.is_file():
                    if not Path('/content').is_dir():
                        raise FileNotFoundError(f'Missing native file {source["filename"]}; fetch is Colab-only')
                    from run_erp import cloud_download
                    local = Path(tmp)/source['filename']
                    cloud_download(source,local)
                if file_digest(local)!=sha:
                    raise RuntimeError('Native ZuCo source differs from the trial archive')
                table,x,b,audit=reader_pairs(local,rows,features['regional_bins'][indices],regions)
            paths = [prefix+'/audit.csv.gz']
            experiment.old.csv(store,paths[0],audit)
            if len(table):
                paths.extend([prefix+'/pairs.csv.gz',prefix+'/features.npz'])
                experiment.old.csv(store,paths[1],table)
                payload=BytesIO()
                np.savez_compressed(payload,post=x,pre=b)
                store.bytes(paths[2],payload.getvalue())
            store.json(prefix+'/complete.json',dict(identity=identity,pairs=len(table),
                       checksums={p:file_digest(store.root/p) for p in paths}))
        if len(table):
            tables.append(table)
            post.append(x)
            pre.append(b)
        else:
            missing.append(dict(subject=subject,reason='No confirmed in-bounds first/second pairs'))
    if not tables:return None,None,None,missing
    return pd.concat(tables,ignore_index=True),np.concatenate(post),np.concatenate(pre),missing
