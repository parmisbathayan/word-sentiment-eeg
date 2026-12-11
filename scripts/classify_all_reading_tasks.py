"""Extend matched TeCo/ZuCo classifiers to individual and pooled reading tasks."""
import argparse
import fcntl
from importlib.metadata import version
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

import cross_dataset_rsa_all_tasks as cache
import linguistic_targets as ling
import matched_v9 as matched
import review_controls as controls
import teco_other_targets as model
from word_sentiment_eeg.common import file_digest
from word_sentiment_eeg.paper_small_checkpoints import ImmutableStore

RESULTS = Path('Results/word_sentiment_eeg')
OUTPUT = 'classification_all_reading_tasks_v1'
BUDGET = 800_000_000
TASKS = {'teco': ['task1','task2','task3'], 'zuco': ['SR','NR','TSR']}
SENTIMENT = {
    'sentiment_binary': ['negative','positive'],
    'neutral_nonneutral': ['neutral','nonneutral'],
    'sentiment_three_class': ['negative','neutral','positive'],
}
GRAMMAR = {
    'pos': ['ADJ','NOUN','VERB'],
    'content_function': ['content','function'],
    'semantic_nouns': ['abstract','physical'],
}
CORE = [*SENTIMENT,'reader_identity','fixation_150','fixation_200','fixation_250']
LANGUAGE = [*GRAMMAR,'word_identity5','word_identity10','reading_task']


def put_csv(store, name, rows, columns=None):
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
    store.bytes(name,cache.old.csv_bytes(frame))


def label_sources(thesis, meta, revised, *, sentiment_only=False):
    """Use frozen task-1 rosters and quality-screened, occurrence-aligned extra labels."""
    archive = thesis/RESULTS/'trial_archive_125hz'
    output = pd.DataFrame(index=meta.index)
    notes = {}
    for dataset, task in [('teco','task1'),('zuco','SR')]:
        ix = np.flatnonzero(meta.dataset.eq(dataset)&meta.task.eq(task))
        for target in ('sentiment_binary','sentiment_three_class'):
            kind = 'binary' if target=='sentiment_binary' else 'three_class'
            folder = thesis/RESULTS/f'classification_similarity/{dataset}/{task}/cases/word_agreement__{kind}__sentence__post__logistic'
            path=folder/'predictions.csv.gz'
            marker=model.read(folder/'result.json')
            sha=file_digest(path)
            if marker['checksums'][path.name]!=sha:
                raise ValueError(f'Frozen sentiment checksum failed for {dataset}/{task}')
            saved=matched.read_csv(path)
            if saved.event_id.duplicated().any() or saved.truth.value_counts().to_dict()!=marker['score']['class_counts']:
                raise ValueError(f'Invalid frozen sentiment roster for {dataset}/{task}')
            roster=saved.set_index('event_id')
            part=meta.iloc[ix]
            values=part.event_id.map(roster.truth)
            readers=part.event_id.map(roster.subject)
            if not readers[values.notna()].eq(part.loc[values.notna(),'subject']).all():
                raise ValueError(f'Frozen sentiment reader mismatch for {dataset}/{task}')
            output.loc[ix,target]=values.to_numpy()
            notes[f'{dataset}/{task}/{target}']=dict(source='frozen task-1 roster',sha256=sha,matched=int(values.notna().sum()))

    ix=np.flatnonzero(meta.dataset.eq('teco') & meta.task.isin(TASKS['teco'][1:]))
    keys=cache.KEYS
    source=meta.iloc[ix][keys].astype(str).reset_index(drop=True)
    teco=source.merge(revised,on=keys,how='left',validate='many_to_one',sort=False)
    if not teco[keys].equals(source) or teco.annotation_status.isna().any():
        raise ValueError('TeCo 2/3 labels do not exactly join to the saved EEG')
    valid=~cache.old.archive.boolean(meta.iloc[ix].amplitude_over_100_uV).to_numpy()
    truth=teco.lexical_context_agreement_class.where(valid)
    output.loc[ix,'sentiment_three_class']=truth.to_numpy()
    output.loc[ix,'sentiment_binary']=truth.where(truth.isin(SENTIMENT['sentiment_binary'])).to_numpy()
    notes['teco/task2+task3/sentiment']=dict(source='reviewed lexical/contextual agreement + native amplitude screen',
                                              sha256=cache.LABEL_SHA,joined=len(teco))
    for task in TASKS['zuco'][1:]:
        zuix=np.flatnonzero(meta.dataset.eq('zuco')&meta.task.eq(task))
        part,proof=cache.old.archive.attach_available_labels(meta.iloc[zuix].reset_index(drop=True).copy(),
                                                              archive,thesis,'zuco',task)
        if proof is None:
            notes[f'zuco/{task}/sentiment']=dict(status='unavailable',reason='No saved annotation source')
            continue
        rows,labels,_=cache.old.archive.selected(part,'word_agreement','three_class')
        output.loc[zuix[rows],'sentiment_three_class']=labels
        binary=np.isin(labels,SENTIMENT['sentiment_binary'])
        output.loc[zuix[rows[binary]],'sentiment_binary']=labels[binary]
        notes[f'zuco/{task}/sentiment']=dict(**proof,matched=len(rows))
    values=output.sentiment_three_class
    output['neutral_nonneutral']=values.replace({'positive':'nonneutral','negative':'nonneutral'})
    if sentiment_only:
        return output, notes
    for name in GRAMMAR:
        output[name]=pd.Series(index=meta.index,dtype=object)
    for dataset, language in [('teco','fa'),('zuco','en')]:
        folder=thesis/RESULTS/f'linguistic_targets/labels/{language}'
        path=folder/'words.csv.gz'
        if not path.is_file() or not (folder/'complete.json').is_file():
            notes[f'{dataset}/grammar']=dict(status='unavailable',reason='Saved Stanza source absent')
            continue
        sha=file_digest(path)
        if model.read(folder/'complete.json')['sha256']!=sha:
            raise ValueError(f'Saved Stanza labels changed for {dataset}')
        loc=np.flatnonzero(meta.dataset.eq(dataset))
        joined=ling.attach(meta.iloc[loc].reset_index(drop=True),matched.read_csv(path))
        for target,col in [('pos','upos'),('content_function','grammar_target'),('semantic_nouns','semantic_class')]:
            truth=joined[col].where(joined.nlp_valid & joined[col].isin(GRAMMAR[target]))
            if target=='semantic_nouns':
                truth=truth.where(joined.dataset.eq('zuco')&joined.task.eq('SR'))
            output.loc[loc,target]=truth.to_numpy()
        notes[f'{dataset}/grammar']=dict(source='saved Stanza annotation',sha256=sha,eligible=int(joined.nlp_valid.sum()))
    for target, truth in [
        ('pos',teco.part_of_speech.map({'noun':'NOUN','verb':'VERB','adjective':'ADJ'})),
        ('content_function',teco.grammatical_class),
        ('semantic_nouns',teco.noun_physical_abstract_class),
    ]:
        output.loc[ix,target]=truth.where(truth.isin(GRAMMAR[target])).to_numpy()
    notes['teco/task2+task3/grammar']=dict(source='agent grammar and noun screen; differs from Stanza',sha256=cache.LABEL_SHA)
    teco_base=thesis/'gpt uploaded files/word_sentiment_eeg/teco/teco_task1_semantic_labels.csv'
    if teco_base.is_file():
        if file_digest(teco_base)!='0def0b7b3c4c2e68875e1ef94c00546f40a074954e095f464cbe038c99e4cd06':
            raise ValueError('Saved TeCo task-1 semantic labels changed')
        loc=np.flatnonzero(meta.dataset.eq('teco')&meta.task.eq('task1'))
        base=meta.iloc[loc].copy()
        base['word_index']=pd.to_numeric(base.word_index).astype(int)
        truth,proof=matched.semantic_labels(base,teco_base)
        output.loc[loc,'semantic_nouns']=truth.to_numpy()
        notes['teco/task1/semantic_nouns']=proof
    else:
        notes['teco/task1/semantic_nouns']=dict(status='unavailable',reason='Reviewed task-1 semantic CSV absent from Drive')
    return output,notes


def acquisition_groups(meta,y,indices,size,seed):
    """Preserve reader, task and true class boundaries inside each split."""
    if size==1:
        groups=np.asarray(indices,dtype=int).reshape(-1,1)
        if not len(groups):
            raise ValueError('No test or train events')
        return groups
    local=meta.iloc[indices][['subject','task']].assign(label=y[indices])
    cap=40 if size=='max40' else int(size)
    rng=np.random.default_rng(seed)
    groups=[]
    for _,rows in local.groupby(['subject','task','label'],sort=True):
        shuffled=rng.permutation(rows.index.to_numpy())
        for start in range(0,len(shuffled),cap):
            part=shuffled[start:start+cap]
            if len(part)==cap or size=='max40':
                groups.append(part)
    if not groups:
        raise ValueError('No complete averaging groups')
    flat=np.concatenate(groups)
    if len(np.unique(flat))!=len(flat) or not np.isin(flat,indices).all():
        raise AssertionError('Repeated event or crossed partition during averaging')
    return groups


def group_support(groups,y,nclasses):
    labels=y[np.fromiter((g[0] for g in groups),dtype=int)]
    return np.bincount(labels,minlength=nclasses)


def configure_target(target, meta, labels):
    if target in SENTIMENT:
        modes=['familiar','sentence','word','reader']
        sizes=[1,2,5,10,20,40,'max40']
        return labels[target], SENTIMENT[target], modes, sizes
    if target in GRAMMAR:
        return labels[target],GRAMMAR[target],['familiar','sentence','word','reader'],[1,10,'max40']
    if target=='reader_identity':
        return meta.subject,sorted(meta.subject.unique()),['familiar','sentence'],[1,10,40,'max40']
    if target.startswith('fixation_'):
        aligned=pd.to_numeric(meta.first_fixation_duration_ms,errors='coerce')
        threshold=int(target.split('_')[1])
        modes=['familiar','sentence','reader'] if threshold==200 else ['familiar']
        return pd.Series(np.where(aligned<threshold,'short','long'),index=meta.index).where(aligned.gt(0)&np.isfinite(aligned)),['long','short'],modes,([1,10,40,'max40'] if threshold==200 else [1,10])
    if target=='reading_task':
        return meta.task,sorted(meta.task.unique()),['familiar','sentence','reader'],[1,10,'max40']
    size=int(target.removeprefix('word_identity'))
    observed=meta.groupby('word_identity').agg(readers=('subject','nunique'),events=('event_id','size'))
    frequencies=meta.drop_duplicates(['sentence_key','word_index']).groupby('word_identity').size().rename('occurrences')
    eligible=observed.join(frequencies).fillna(0)
    eligible=eligible[(eligible.readers>=6)&(eligible.occurrences>=3)&(eligible.events>=50)]
    eligible=eligible.loc[eligible.index.str.contains(r'\w',regex=True)]
    words=eligible.sort_values(['occurrences','events'],ascending=False,kind='stable').index[:size].tolist()
    if len(words)<size:
        raise ValueError(f'Only {len(words)} word identities meet the coverage rule for {size} classes')
    return meta.word_identity.where(meta.word_identity.isin(words)),sorted(words),['familiar','sentence','reader'],[1,10,'max40']


def run_fold(meta,y,X,classes,outer,inner,size,fold):
    train,test,audit=outer
    seed=model.SEED+fold
    train_groups=acquisition_groups(meta,y,train,size,seed+2000)
    test_groups=acquisition_groups(meta,y,test,size,seed+3000)
    if group_support(train_groups,y,len(classes)).min()==0 or group_support(test_groups,y,len(classes)).min()<2:
        raise ValueError('Outer split has insufficient averages per class')
    test_task=meta.task.to_numpy()[np.fromiter((g[0] for g in test_groups),dtype=int)]
    task_counts={}
    for task in sorted(meta.task.unique()):
        test_sizes=[len(g) for g,name in zip(test_groups,test_task) if name==task]
        train_sizes=[len(g) for g in train_groups if meta.task.iat[g[0]]==task]
        task_counts[task]=dict(samples=len(test_sizes),trials=sum(test_sizes),
                               group_mean=float(np.mean(test_sizes)) if test_sizes else None,
                               train_samples=len(train_sizes),train_trials=sum(train_sizes))
    inner_groups=[]
    selection_reason=None
    results={}
    fixed_models=[('fixed_eeg','regional_bins','lr_1'),('pre_onset','pre_control','lr_1'),
                  ('dummy','regional_bins','dummy')]
    if 'task_control' in X:
        fixed_models.append(('task_only','task_control','lr_1'))
    for label,name,algorithm in fixed_models:
        try:
            score=ling.limited_score(meta,y,X[name],(train_groups,test_groups),algorithm,len(classes),True)
            results[label]=dict(**score,input=name,model=algorithm)
        except ValueError as error:
            results[label]=dict(reason=str(error),input=name,model=algorithm)
    candidates=[]
    if not isinstance(inner,list):
        selection_reason=inner
    else:
        try:
            for j,(tr,te,_) in enumerate(inner):
                gs=(acquisition_groups(meta,y,tr,size,model.SEED+fold*10+j),
                    acquisition_groups(meta,y,te,size,model.SEED+fold*10+j+1000))
                if group_support(gs[0],y,len(classes)).min()==0 or group_support(gs[1],y,len(classes)).min()<2:
                    raise ValueError('Inner validation has insufficient averages per class')
                inner_groups.append(gs)
        except ValueError as error:
            selection_reason=str(error)
    if selection_reason is None:
        def validate(name, algorithm):
            try:
                values=[dict(status='completed',**ling.limited_score(meta,y,X[name],gs,algorithm,len(classes))) for gs in inner_groups]
                ba=model.pooled(values)
                candidates.append(dict(input=name,model=algorithm,validation_ba=ba))
            except ValueError as error:
                candidates.append(dict(input=name,model=algorithm,validation_ba=None,reason=str(error)))
        def ranked():
            return sorted([c for c in candidates if c['validation_ba'] is not None],
                          key=lambda c:(-c['validation_ba'],c['input'],c['model']))
        for name in sorted(set(X)-{'pre_control','task_control'}):
            validate(name,'lr_1')
        for choice in ranked()[:3]:
            for algorithm in model.MODELS:
                if algorithm!='lr_1':
                    validate(choice['input'],algorithm)
        choices=ranked()
        if choices:
            winner=choices[0]
            try:
                score=ling.limited_score(meta,y,X[winner['input']],(train_groups,test_groups),winner['model'],len(classes),True)
                results['selected_eeg']=dict(**score,**winner)
            except ValueError as error:
                selection_reason=str(error)
        else:
            selection_reason='No model had two valid inner folds'
    if selection_reason:
        results['selected_eeg']=dict(reason=selection_reason)
    return dict(results=results,development=candidates,test_task=test_task.tolist(),contributions=task_counts,
                audit=audit,train_groups=np.asarray([len(g) for g in train_groups]).tolist(),
                test_group_sizes=[len(g) for g in test_groups])


def evaluate(table,y,X,classes,modes,sizes,store,scope,target):
    trials=[]; missing=[]; contribution=[]; development=[]
    for mode in modes:
        try:
            outer=ling.safe_splits(table,y,np.arange(len(table)),mode,3,model.SEED)
        except ValueError as e:
            missing.extend(dict(target=target,mode=mode,size=str(size),reason=str(e)) for size in sizes)
            continue
        for fold, split in enumerate(outer):
            try:
                inner=ling.safe_splits(table,y,split[0],mode,2,model.SEED+100+fold)
            except ValueError as e:
                inner=str(e)
            for size in sizes:
                key=f'fits/{target}/{mode}/fold{fold+1}/size{size}'
                result=model.case(store,key,lambda:run_fold(table,y,X,classes,split,inner,size,fold))
                common=dict(target=target,mode=mode,fold=fold+1,size=str(size))
                if result['status']!='completed':
                    missing.append(dict(**common,reason=result['reason']))
                    continue
                development.extend(dict(**common,**r) for r in result['development'])
                contribution.extend(dict(**common,task=t,**r) for t,r in result['contributions'].items())
                for variant,row in result['results'].items():
                    if 'reason' in row:
                        missing.append(dict(**common,variant=variant,reason=row['reason']))
                        continue
                    base=dict(**common,variant=variant,classes=classes,chance=1/len(classes),status='completed')
                    trials.append(dict(**base,**row,test_task=result['test_task'],
                                       test_group_sizes=result['test_group_sizes'],
                                       overlap_purged=result['audit']['purged_training']))
                print(f'{scope} {target} {mode} fold {fold+1}/3 average {size}: {len(result["test_task"])} evaluated samples',flush=True)
    return trials,missing,contribution,development


def score_rows(live_rows):
    if not live_rows:
        return pd.DataFrame(),pd.DataFrame()
    scores=model.summarize(live_rows).rename(columns={'test_examples':'number_of_evaluated_samples'})
    subgroup=[]
    frame=pd.DataFrame(live_rows)
    for (target,mode,size,variant),rows in frame.groupby(['target','mode','size','variant'],sort=True):
        classes=rows.classes.iloc[0]
        for task in sorted({task for tasks in rows.test_task for task in tasks}):
            truth=[];prediction=[]; folds=0; epochs=0
            for row in rows.itertuples():
                mask=np.asarray(row.test_task)==task
                if mask.any():
                    folds+=1
                    truth.extend(np.asarray(row.truth)[mask])
                    prediction.extend(np.asarray(row.prediction)[mask])
                    epochs+=int(np.asarray(row.test_group_sizes)[mask].sum())
            supported=len(rows)==3 and folds==3 and set(truth)==set(range(len(classes)))
            subgroup.append(dict(target=target,mode=mode,size=size,variant=variant,task=task,
                number_of_evaluated_samples=len(truth),test_events=epochs,task_contributing_folds=folds,
                balanced_accuracy=balanced_accuracy_score(truth,prediction) if supported else None,
                macro_f1=f1_score(truth,prediction,labels=range(len(classes)),average='macro',zero_division=0) if supported else None,
                reason='' if supported else 'At least one missing task fold or class'))
    return scores,pd.DataFrame(subgroup)


def analyze_scope(meta,labels,features,dataset,scope,targets,store,preflight):
    coverage=[]; scores=[]; predictions=[]; task_scores=[]; unavailable=[]; contribution=[]; development=[]; metadata_rows=[]; metadata_missing=[]
    for target in targets:
        try:
            truth,classes,modes,sizes=configure_target(target,meta,labels)
            mask=truth.isin(classes).to_numpy()
            loc=np.flatnonzero(mask)
            if not len(loc) or set(truth.iloc[loc])!=set(classes):
                raise ValueError('Missing one or more required classes in this scope')
        except ValueError as e:
            unavailable.append(dict(target=target,reason=str(e)))
            continue
        table=meta.iloc[loc].reset_index(drop=True)
        y=pd.Categorical(truth.iloc[loc],categories=classes).codes.astype(int)
        for task in sorted(meta.task.unique()):
            idx=np.flatnonzero(table.task.eq(task))
            count=np.bincount(y[idx],minlength=len(classes))
            for code,(label,n) in enumerate(zip(classes,count)):
                words=table.iloc[idx[y[idx]==code]].word.drop_duplicates().head(4)
                coverage.append(dict(target=target,task=task,label=label,trials=int(n),examples=' | '.join(map(str,words))))
        if preflight:
            continue
        X={key:arr[loc] for key,arr in features.items()}
        if scope=='pooled' and target in SENTIMENT:
            X['task_control']=pd.get_dummies(table.task).to_numpy(np.float32)
        a,b,c,d=evaluate(table,y,X,classes,modes,sizes,store,f'{dataset}/{scope}',target)
        summary, per_task=score_rows(a)
        scores.extend(summary.to_dict('records'));task_scores.extend(per_task.to_dict('records'))
        if a:
            predictions.extend({key: value for key,value in row.items() if key not in {'truth','prediction','test_task','test_group_sizes','confusion','warnings','classes'}} for row in a)
        unavailable.extend(b);contribution.extend(c);development.extend(d)
        if target in (*SENTIMENT,*GRAMMAR,'word_identity5','word_identity10'):
            # The same sentence and word position can appear in several tasks.
            # Collapse it once across readers and tasks, without copying EEG scores.
            collapsed=table.assign(task='pooled') if scope=='pooled' else table
            crows,cmissing=controls.run_standalone(collapsed,y,classes,target,store,sizes)
            metadata_rows.extend(crows);metadata_missing.extend(cmissing)
    if not preflight and 'fixation_200' in targets:
        qualified=meta.assign(task='pooled') if scope=='pooled' else meta
        crows,cmissing=matched.occurrence_duration(qualified,store)
        metadata_rows.extend(crows);metadata_missing.extend(cmissing)
    return dict(coverage=coverage,scores=scores,task_breakdown=task_scores,fold_scores=predictions,
                unavailable=unavailable,task_contributions=contribution,model_selection=development,
                occurrence_controls=metadata_rows,occurrence_unavailable=metadata_missing)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--thesis-root',type=Path,required=True)
    p.add_argument('--dataset',choices=['both','teco','zuco'],default='both')
    p.add_argument('--suite',choices=['core','language','numeric'],default='core')
    p.add_argument('--scope',choices=['all','pooled','individual'],default='all')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--parallel-suite',action='store_true',
                   help='Use suite-scoped provenance and storage accounting for a separate Colab session')
    p.add_argument('--free-drive-bytes',type=int,required=True)
    args=p.parse_args()
    if sys.platform=='darwin':
        raise SystemExit('Use the Colab CPU runtime for this workflow')
    root=args.thesis_root/RESULTS/OUTPUT
    lock=Path(tempfile.gettempdir(),'classification-all-reading-tasks.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    suite_prefix=Path(args.suite)
    store_root,case_prefix,budget=(root/suite_prefix,Path(),BUDGET//2) if args.parallel_suite else (root,suite_prefix,BUDGET)
    print(f'CHECKPOINT STORE: {store_root}',flush=True)
    store=ImmutableStore(store_root,budget)
    if args.free_drive_bytes < max(0,budget-store.used):
        raise OSError(f'Mounted Drive reports {args.free_drive_bytes/1e6:.0f} MB free. '
                      f'This run reserves up to {max(0,budget-store.used)/1e6:.0f} MB. '
                      'Mount the Zyion Drive with the saved caches and more free space.')
    datasets=TASKS if args.dataset=='both' else [args.dataset]
    scopes={dataset:(['pooled'] if args.scope=='pooled' else TASKS[dataset]
                     if args.scope=='individual' else ['pooled',*TASKS[dataset]]) for dataset in datasets}
    pending=[]
    for dataset,names in scopes.items():
        for scope in names:
            run=matched.Partition(store,case_prefix/dataset/scope)
            complete=run.root/'complete.json'
            if not args.preflight and complete.is_file():
                marker=model.read(complete)
                if marker['status']!='completed' or any(file_digest(run.root/f'{name}.csv')!=sha
                                                        for name,sha in marker['tables'].items()):
                    raise ValueError(f'Changed completed output for {args.suite}/{dataset}/{scope}')
                print(f'KEEP COMPLETED {args.suite} {dataset}/{scope}',flush=True)
            else:
                pending.append((dataset,scope,run))
    if not pending:
        return
    m,post,pre,revised,source,invalid=cache.load(args.thesis_root)
    labels,notes=label_sources(args.thesis_root,m,revised)
    m['word_index']=pd.to_numeric(m.word_index,errors='raise').astype(int)
    m['word_identity']=m.word.map(ling.normalize)
    store.json('source.json',source)
    store.json('labels.json',notes)
    put_csv(store,'invalid_feature_events.csv',invalid)
    store.json('protocol.json',dict(seed=model.SEED,groups='reader/task/class, within split',
        overlap_purge_ms=1000,outer_folds=3,inner_folds=2,fit_cap=ling.CAP,
        model_grid=model.MODELS,software={name:version(name) for name in ('numpy','pandas','scikit-learn','scipy')},
        code={str(Path(__file__).name):file_digest(Path(__file__)),Path(cache.__file__).name:file_digest(Path(cache.__file__))}))
    features=model.regional_inputs(post,pre)
    for dataset,scope,run in pending:
        mask=m.dataset.eq(dataset)&(True if scope=='pooled' else m.task.eq(scope))
        meta=m.loc[mask].reset_index(drop=True)
        views={key: x[mask.to_numpy()] for key,x in features.items()}
        targets=(CORE if args.suite=='core' else LANGUAGE if scope=='pooled' else LANGUAGE[:-1])
        if args.suite=='numeric':
            if args.preflight:
                raise SystemExit('Use core or language for label preflight')
            values, missing = controls.run_numeric(meta,views,run)
            result=dict(numeric=values,numeric_unavailable=missing)
        else:
            result=analyze_scope(meta,labels.loc[mask].reset_index(drop=True),views,dataset,scope,targets,run,args.preflight)
        names=['coverage','unavailable'] if args.preflight else list(result)
        names=[name for name in names if name in result]
        for name in names:
            rows=result[name]
            put_csv(run,('preflight_' if args.preflight else '')+f'{name}.csv',rows)
        if not args.preflight:
            run.json('complete.json',dict(status='completed',tables={name:file_digest(run.root/f'{name}.csv') for name in names}))
        print(f'{"PREFLIGHT" if args.preflight else "COMPLETE"} {args.suite} {dataset}/{scope}',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
