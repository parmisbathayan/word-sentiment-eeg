"""Preflight and run all-task RSA using verified saved regional feature caches."""
import argparse
import fcntl
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cross_dataset_rsa as old
from word_sentiment_eeg.common import digest, file_digest
from word_sentiment_eeg.paper_small_checkpoints import ImmutableStore

SCOPES = {
    'pooled': None,
    'reading_1': [('teco', 'task1'), ('zuco', 'SR')],
    'reading_2': [('teco', 'task2'), ('zuco', 'NR')],
    'reading_3': [('teco', 'task3'), ('zuco', 'TSR')],
}
KEYS = ['task', 'sentence_key', 'tokenization_key', 'word_index', 'word']
LABEL_FILE = 'annotations_reviewed_v2.csv'
LABEL_SHA = 'df7b84241c5a1ef8e0f2551e5bc51d6b3280aa3686d75024548df4473046ab5f'
BUDGET = 650_000_000
VAE_CLIP_STD = 12.0
MAX_ABS_CACHED_VOLTAGE_UV = 10_000.0


def read_rows(path):
    return pd.read_csv(path, keep_default_na=False, dtype={key: str for key in KEYS})


def verified_labels(prepared):
    source = prepared / LABEL_FILE
    if not source.is_file() or file_digest(source) != LABEL_SHA:
        raise ValueError(f'TeCo task 2/3 revised label file missing or changed: {source}')
    table = read_rows(source)
    inventory = read_rows(prepared / 'annotation_inventory.csv')
    for frame in (table, inventory):
        if frame.duplicated(KEYS[:-1]).any() or frame.task.value_counts().to_dict() != {'task2': 3145, 'task3': 6368}:
            raise ValueError('Invalid TeCo word-occurrence roster')
    if set(map(tuple, table[KEYS].values)) != set(map(tuple, inventory[KEYS].values)):
        raise ValueError('Revised labels do not exactly cover the archived TeCo words')
    agreed = table.lexical_class.where(table.lexical_class.eq(table.contextual_word_class)
        & table.lexical_class.isin(['negative','neutral','positive']), '')
    if not table.lexical_context_agreement_class.eq(agreed).all():
        raise ValueError('Revised sentiment agreement column is inconsistent')
    if not table.annotation_status.isin(['agent_reviewed_not_human_gold','human_reviewed']).all():
        raise ValueError('Expected fully reviewed TeCo annotations')
    return table


def audit_voltage(meta, post, pre):
    """Flag corrupted epochs using a fixed, label-independent cache sanity limit."""
    post_peak = np.max(np.abs(post.astype(np.float64)), axis=1)
    pre_peak = np.max(np.abs(pre.astype(np.float64)), axis=1)
    finite = np.isfinite(post_peak) & np.isfinite(pre_peak)
    excessive = finite & (np.maximum(post_peak, pre_peak) > MAX_ABS_CACHED_VOLTAGE_UV)
    bad = ~finite | excessive
    removed = meta.loc[bad, ['dataset','task','subject','event_id']].copy()
    removed['post_max_abs_uV'] = post_peak[bad]
    removed['pre_max_abs_uV'] = pre_peak[bad]
    removed['reason'] = np.where(finite[bad], 'outside_cache_voltage_sanity_limit', 'nonfinite_cached_feature')
    return bad, removed


def load(thesis):
    base = thesis / 'Results/word_sentiment_eeg'
    source = base / 'classification_similarity'
    archive = base / 'trial_archive_125hz'
    prepared = base / 'teco_task23_preparation'
    revised = verified_labels(prepared)
    manifest = old.read(prepared / 'feature_manifest.json')
    if (manifest['status'] != 'completed' or len(manifest['recordings']) != 24
            or digest(manifest['protocol']['regional_features']) != digest(old.archive.FEATURE_SPEC)
            or manifest['protocol']['filter_hz'] != 40 or manifest['protocol']['output_hz'] != 125):
        raise ValueError('TeCo 2/3 cache protocol or coverage differs')
    if old.read(source / 'manifest.json')['status'] != 'completed':
        raise ValueError('Original saved feature run is incomplete')
    originals, _ = old.archive.load_completed(archive)
    tables, post, pre, proof = [], [], [], []
    for r in sorted(originals, key=lambda r: (r['dataset'],r['task'],r['subject'])):
        print('VERIFY CACHED',r['dataset'],r['task'],r['subject'],flush=True)
        m,x,p,_,identity = old.labels.cached_record(archive,source,r)
        tables.append(m); post.append(x); pre.append(p)
        proof.append(dict(dataset=r['dataset'],**identity))
    for r in sorted(manifest['recordings'], key=lambda r: (r['task'],r['reader'])):
        folder = prepared / 'features' / 'teco' / r['task'] / r['reader']
        print('VERIFY CACHED teco',r['task'],r['reader'],flush=True)
        if old.read(folder/'manifest.json') != r:
            raise ValueError(f'Reader checkpoint differs from completed manifest: {folder}')
        for name in ('events.csv.gz','features.npz'):
            if file_digest(folder/name) != r['checksums'][name]:
                raise ValueError(f'Inconsistent reader cache: {folder/name}')
        m = read_rows(folder/'events.csv.gz')
        if (len(m)!=r['epochs'] or not m.status.eq('archived').all() or not m.dataset.eq('teco').all()
                or not m.task.eq(r['task']).all() or not m.subject.eq(r['reader']).all()):
            raise ValueError(f'Metadata mismatch in {folder}')
        with np.load(folder/'features.npz',allow_pickle=False) as f:
            if f['event_id'].astype(str).tolist()!=m.event_id.astype(str).tolist():
                raise ValueError(f'Feature IDs differ in {folder}')
            post.append(f['post']); pre.append(f['pre'])
        tables.append(m)
        proof.append(dict(dataset='teco',task=r['task'],reader=r['reader'],cache_sha256=file_digest(folder/'manifest.json')))
    m = pd.concat(tables,ignore_index=True)
    sizes=m.groupby(['dataset','task']).subject.nunique()
    expected={pair for tasks in SCOPES.values() if tasks for pair in tasks}
    if set(sizes.index)!=expected or not sizes.eq(12).all() or m.event_id.duplicated().any():
        raise ValueError('Expected 12 readers for each of six tasks and unique event IDs')
    for dataset, tasks in m.groupby('dataset'):
        if tasks.subject.nunique()!=12:
            raise ValueError(f'{dataset}: reader IDs differ across tasks')
    x,p=np.concatenate(post),np.concatenate(pre)
    if x.shape!=(len(m),48) or p.shape!=(len(m),12):
        raise ValueError('Expected 48 post-onset and 12 pre-onset features')
    invalid, voltage_audit = audit_voltage(m,x,p)
    duplicate=m.duplicated(['dataset','task','subject','sentence_position','onset_sample_sentence_0based'],keep=False)
    has_signal=m.signal_sha256.notna() & m.signal_sha256.ne('')
    duplicate |= has_signal & m.signal_sha256.duplicated(keep=False)
    keep=~(duplicate.to_numpy() | invalid)
    m=m.loc[keep].reset_index(drop=True)
    if not m.groupby(['dataset','task']).subject.nunique().reindex(sizes.index).eq(sizes).all():
        raise ValueError('Cache quality exclusions removed all events from at least one reader/task')
    m['source_key']=(m.dataset.astype(str)+'/'+m.task.astype(str)+'/'+m.sentence_key.astype(str)
                     +'/'+m.word_index.astype(str))
    m['reader']=m.dataset.astype(str)+'/'+m.subject.astype(str)
    return m,x[keep],p[keep],revised,dict(readers=proof,duplicates_removed=int(duplicate.sum()),
                                          cache_voltage_invalid_removed=int(invalid.sum()),
                                          cache_voltage_duplicate_overlap=int((invalid & duplicate.to_numpy()).sum()),
                                          revised_labels_sha256=LABEL_SHA),voltage_audit


def build_targets(thesis,meta,revised):
    extra_teco=meta.dataset.eq('teco') & meta.task.isin(['task2','task3'])
    extra_zuco=meta.dataset.eq('zuco') & meta.task.isin(['NR','TSR'])
    t=meta.loc[extra_teco,KEYS].astype(str).merge(revised,on=KEYS,how='left',validate='many_to_one',sort=False)
    if t.annotation_status.isna().any():raise ValueError('Unjoined TeCo task 2/3 EEG event')
    if not t[KEYS].equals(meta.loc[extra_teco,KEYS].astype(str).reset_index(drop=True)):
        raise ValueError('TeCo label join changed event order')
    archive=thesis/'Results/word_sentiment_eeg/trial_archive_125hz'
    targets,definitions = {},{}
    for target in old.TARGETS:
        if target=='fixation_200':
            y,classes,proof=old.target_labels(thesis,meta,target)
        elif target in ('sentiment_binary','neutral_nonneutral'):
            y,classes,proof=old.frozen_labels(thesis,meta,target)
            truth=t.lexical_context_agreement_class
            if target=='neutral_nonneutral':
                truth=truth.replace({'positive':'nonneutral','negative':'nonneutral'})
            ix=np.flatnonzero(extra_teco)
            y[ix]=pd.Categorical(truth,categories=classes).codes
            y[ix[old.archive.boolean(meta.iloc[ix].amplitude_over_100_uV).to_numpy()]]=-1
            proof.append(dict(dataset='teco',tasks=['task2','task3'],sha256=LABEL_SHA,exact_join_events=len(t)))
            for task in ('NR','TSR'):
                ix=np.flatnonzero(extra_zuco & meta.task.eq(task))
                part,source=old.archive.attach_available_labels(meta.iloc[ix].reset_index(drop=True).copy(),archive,thesis,'zuco',task)
                if source is None:raise ValueError(f'Missing reviewed ZuCo labels: {task}')
                rows,values,_=old.archive.selected(part,'word_agreement','three_class')
                if target=='neutral_nonneutral':
                    values=np.where(values=='neutral','neutral','nonneutral')
                y[ix[rows]]=pd.Categorical(values,categories=classes).codes
                proof.append(dict(dataset='zuco',task=task,**source))
        else:
            try:
                y,classes,proof=old.target_labels(thesis,meta,target)
            except FileNotFoundError as error:
                print(f'UNAVAILABLE saved grammar annotations: {error.filename}',flush=True)
                y=np.full(len(meta),-1,int)
                classes=['NOUN','VERB','ADJ'] if target=='pos' else ['content','function']
                proof=[dict(status='unavailable',source=error.filename)]
            truth=t.part_of_speech.map({'noun':'NOUN','verb':'VERB','adjective':'ADJ'}) if target=='pos' else t.grammatical_class
            y[np.flatnonzero(extra_teco)]=pd.Categorical(truth,categories=classes).codes
            proof.append(dict(dataset='teco',tasks=['task2','task3'],sha256=LABEL_SHA,
                              method='conservative agent grammar screen; different from the saved Stanza source'))
        targets[target]=(y,classes)
        definitions[target]=dict(classes=classes,proof=proof)
    return targets,definitions


def coverage(meta,targets):
    folds=old.c.reader_folds(meta)
    rows=[]
    for name,(y,classes) in targets.items():
        for (dataset,task,reader),g in meta.groupby(['dataset','task','subject']):
            counts=np.bincount(y[g.index][y[g.index]>=0],minlength=len(classes))
            groups=min(4,int(counts.min())//40)
            for label,n in zip(classes,counts):
                rows.append(dict(target=name,dataset=dataset,task=task,reader=reader,
                    fold=int(folds[g.index[0]])+1,label=label,trials=int(n),exact40_groups_per_class=groups))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--thesis-root',type=Path,required=True)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--free-drive-bytes',type=int,required=True)
    args=p.parse_args()
    root=args.thesis_root/'Results/word_sentiment_eeg/cross_dataset_rsa_all_tasks_v3'
    lock=Path(tempfile.gettempdir(),'cross-dataset-rsa-all-tasks.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    store=ImmutableStore(root,BUDGET)
    if not args.preflight and args.free_drive_bytes < max(0,BUDGET-store.used):
        raise OSError('Insufficient free Drive space for the capped RSA run')
    marker=root/'complete.json'
    if marker.exists():
        for name,sha in old.read(marker)['checksums'].items():
            if file_digest(root/name)!=sha:raise ValueError('Completed output changed: '+name)
        print('KEEP VERIFIED COMPLETE ALL-TASK RSA',flush=True)
        return
    m,x,p,labels,proof,voltage_audit=load(args.thesis_root)
    store.bytes('invalid_feature_events.csv',old.csv_bytes(voltage_audit))
    print(f'CACHE VOLTAGE AUDIT: removed {len(voltage_audit)} invalid feature rows',flush=True)
    if len(voltage_audit):
        print(voltage_audit.groupby(['dataset','task','reason']).size().to_string(),flush=True)
    targets,definitions=build_targets(args.thesis_root,m,labels)
    counts=coverage(m,targets)
    store.json('source_identity.json',proof)
    store.json('target_definitions.json',definitions)
    store.bytes('class_counts.csv',old.csv_bytes(counts))
    print(counts.drop_duplicates(['dataset','task','reader','target']).groupby(['target','dataset','task'])
          .exact40_groups_per_class.agg(readers_with_groups=lambda s:int(s.gt(0).sum()),groups_per_class='sum').to_string(),flush=True)
    if args.preflight:
        print('ALL-TASK RSA PREFLIGHT COMPLETE; no model training',flush=True)
        return
    import sys,torch
    from importlib.metadata import version
    if sys.platform=='darwin' or not torch.cuda.is_available():raise SystemExit('Use the GPU cloud runtime')
    store.json('protocol.json',dict(task1_reference=old.SPEC,scopes=SCOPES,budget=BUDGET,
        vae_clip_standardized_input=VAE_CLIP_STD,
        max_abs_cached_regional_voltage_uV=MAX_ABS_CACHED_VOLTAGE_UV,
        inference='Three held-out-reader folds and all-data descriptive; mean across all 3 regroupings for inference',
        software={n:version(n) for n in ('numpy','pandas','scipy','torch','scikit-learn','matplotlib')},
        checksums={name:file_digest(old.ROOT/'scripts'/name) for name in (
            'cross_dataset_rsa_all_tasks.py','cross_dataset_rsa.py','cross_dataset_rsa_core.py',
            'cross_dataset_rsa_regroup_test.py','analyze_trial_archive.py','linguistic_targets.py')}))
    result, summary=old.run(m,x,p,targets,store,'cuda',task_scopes=SCOPES,joint_regroupings=True,vae_clip=VAE_CLIP_STD)
    checksums={str(f.relative_to(root)):file_digest(f) for f in root.rglob('*') if f.is_file()
               and f.relative_to(root).as_posix() not in {'complete.json','runtime_status.json','preflight_status.json'}}
    store.json('complete.json',dict(status='completed',result_rows=len(result),heldout_rows=len(summary),checksums=checksums))
    print('ALL-TASK RSA COMPLETE:',root,flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):main()
