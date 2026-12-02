#!/usr/bin/env python3
"""Exploratory, block-respecting null tests for existing v9 experiment families.

Run in Colab. Reads saved features/labels only; never extracts EEG or downloads NLP
models. Every statistic is gated against its original saved score before testing.
"""
import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json, os, sys, time, warnings
import numpy as np
import pandas as pd
from v9_significance_core import (VERSION,BlockLabels,ReaderLabels,TaskLabels,Checkpoints,adjust,digest,finite,mc_result,swap_pairs)

BASE_REVISION='19d3059a05ddf8a808ba17c9cd1a49ec0b6a0d41'
FAILED_LOADER_SCRIPT_SHA256='6459ef14686fc8e3f91a696f4081b8ac3e02c73ec932db9480d92109260adcbe'
REFERENCE_PARSER_SCRIPT_SHA256='9416ee770a832eb0dea7b152446f69ca277be239e7255ec652b6b2e35de94733'


def historical(root):
    """Use a separate pinned source checkout, not another chat's changing scripts."""
    import subprocess
    root=Path(root)
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if revision!=BASE_REVISION:raise ValueError('Historical helper revision differs from the prespecified v9 base')
    sys.path[:0]=[str(root/'scripts'),str(root/'src')]
    import teco_other_targets as t, linguistic_targets as l, review_controls as c
    import review_fixations as f, teco_average40 as initial, teco_spatial40 as spatial
    import teco_classification_sweep as sweep
    return t,l,c,f,initial,spatial,sweep


def read(path):return json.loads(Path(path).read_text())
def normsize(v):
    if str(v).lower()=='max40':return 'max40'
    return str(int(float(v)))
def key(mode,size,variant):return f'{mode}__{normsize(size)}__{variant}'


def verified_csv(root,name):
    path=root/name;marker=read(root/'complete.json')
    if marker.get('status')!='completed':raise ValueError('Historical run is not completed: '+str(root))
    expected=marker.get('checksums',{}).get(name)
    if not expected or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Historical output is not checksum-verified: '+str(path))
    return pd.read_csv(path,keep_default_na=False)


def checked(path, expected):
    if sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError('Cache checksum mismatch: '+str(path))


def reference_number(value):
    if value is None or (isinstance(value,str) and not value.strip()):return None
    try:number=float(value)
    except (ValueError,TypeError) as error:raise ValueError('Malformed historical numeric field: '+str(value)) from error
    return number if np.isfinite(number) else None


@dataclass
class Batch:
    name:str
    kind:str
    target:str
    meta:object
    y:object
    features:dict
    classes:list
    reference:dict
    conditions:list
    provenance:dict


def reference_table(frame,variants,mode='mode',size='size',variant='variant',score='balanced_accuracy'):
    out={}
    for r in frame.to_dict('records'):
        if r.get(variant) not in variants:continue
        value=r.get(score)
        # keep_default_na=False makes a numeric column containing any blank an
        # object column: its valid scores can arrive as numeric STRINGS.
        value=reference_number(value)
        try:folds=float(r.get('completed_folds',3))
        except (ValueError,TypeError) as error:raise ValueError('Malformed historical completed-fold count') from error
        complete=folds==3 and value is not None and np.isfinite(value)
        identity=key(r[mode],r[size],r[variant])
        if identity in out:raise ValueError('Duplicate historical summary key: '+identity)
        out[identity]=dict(observed=float(value) if complete else None,
            test_examples=reference_number(r.get('test_examples',r.get('test_events'))),reference=r)
    return out


def legacy_reference(reference):
    """Reproduce old bookkeeping keys, without changing effective baselines.

    Reference parsing does not affect a model fit or null statistic. Keeping the
    original checkpoint signature lets those expensive fits remain reusable.
    The corrected values live in the effective hypothesis inventory and CSV.
    """
    out={k:dict(r) for k,r in reference.items()}
    for r in out.values():
        original=r.get('reference',{})
        if 'balanced_accuracy' not in original:continue
        value=original['balanced_accuracy']
        complete=original.get('completed_folds',3)==3 and isinstance(value,(int,float)) and np.isfinite(value)
        r['observed']=float(value) if complete else None
        r['test_examples']=original.get('test_examples',original.get('test_events'))
    return out


def conditions(reference):
    result={}
    for k in reference:
        mode,size,variant=k.split('__');result.setdefault((mode,size),[]).append(variant)
    return [(mode,size,sorted(variants)) for (mode,size),variants in sorted(result.items())]


def inventory(root,modules):
    """Freeze the whole comparison family before seeing any null results."""
    t=modules[0];rows=[]
    def add(name,kind,target,ref):
        for k,r in ref.items():
            mode,size,v=k.split('__')
            rows.append(dict(test_id=name+'__'+k,batch=name,target=target,mode=mode,size=size,variant=v,
                test_family=family_kind(kind,v),reference_statistic=r['observed'],
                reference_number_evaluated_samples=r.get('test_examples'),observed=None,
                status='pending',null=[],null_fit_failures=0))
    variants=['fixed_eeg','selected_eeg','pre_control']
    for name,targets in [('teco_other_targets',list(t.PLAN)),
                         ('teco_sentiment_unseen_readers',['sentiment_binary','neutral_nonneutral','sentiment_three_class']),
                         ('linguistic_targets',['pos','content_function','word_identity5','word_identity10','semantic_nouns','zuco_reading_task'])]:
        frame=verified_csv(root/name,'summary.csv')
        for target in targets:add(name+'__'+target,'standard',target,reference_table(frame[frame.target.eq(target)],variants))
    frame=verified_csv(root/'teco_average40','scores.csv')
    frame=frame[frame.model.eq('logistic')&frame.feature.isin(['post','pre'])].copy()
    frame['variant']=frame.feature.map({'post':'fixed_eeg','pre':'pre_control'});frame['size']=frame.maximum_trials.map(lambda n:1 if int(n)==1 else 'max40')
    add('initial_binary','initial','sentiment_binary',reference_table(frame,['fixed_eeg','pre_control'],mode='split'))
    frame=verified_csv(root/'teco_spatial40','scores.csv');refs={}
    for (size,v),g in frame[~frame.variant.isin(['word_eye_control','dummy'])].groupby(['size','variant']):
        refs[key('reader',size,v)]=dict(observed=float(g.balanced_accuracy.mean()),test_examples=float(g.test_examples.mean()))
    add('spatial_binary','spatial','sentiment_binary',refs)
    add('sweep_binary','sweep','sentiment_binary',reference_table(verified_csv(root/'teco_classification_sweep','summary.csv'),['fixed_reference','selected_eeg','pre_control']))
    follow=root/'experiment_review_followup'
    add('paired_fixations','paired','confirmed_fixation_repetition',reference_table(verified_csv(follow,'confirmed_fixation_results.csv'),['fixed_eeg','lda_eeg','pre_control','metadata_four'],variant='model'))
    frame=verified_csv(follow,'corrected_occurrence_controls.csv')
    for target,g in frame[frame.model.eq('metadata_four')&~frame.target.eq('repetition')].groupby('target'):
        add('control__'+target,'control',target,reference_table(g,['metadata_four'],variant='model'))
    frame=verified_csv(follow,'eeg_numeric_predictions.csv')
    for target,g in frame.groupby('target'):
        refs={}
        for mode,gg in g.groupby('mode'):
            dummy=float(gg[gg.model.eq('dummy')].mean_absolute_error.iloc[0])
            for r in gg[~gg.model.eq('dummy')].to_dict('records'):
                refs[key(mode,1,r['model'])]=dict(observed=dummy-float(r['mean_absolute_error']),test_examples=r['test_events'])
        add('numeric__'+target,'numeric',target,refs)
    if len({r['test_id'] for r in rows})!=len(rows):raise ValueError('Duplicate planned hypothesis')
    return rows


class Pools:
    def __init__(self,thesis,modules):
        self.thesis=Path(thesis);self.t,self.l,self.c,self.f,self.initial,self.s,self.sw=modules
        self.root=self.thesis/'Results/word_sentiment_eeg';self.cache={};self.sources={}
    def pool(self,dataset):
        if dataset not in self.cache:
            # The pinned historical function accepts only (thesis,dataset).
            # Filter its archive inventory BEFORE loading/deduplication, so future
            # TeCo tasks cannot alter this task-1 historical experiment.
            from unittest.mock import patch
            original=self.l.a.load_completed
            def scoped_inventory(*args,**kwargs):
                records,audit=original(*args,**kwargs)
                if dataset=='teco':records=[r for r in records if r['dataset']!='teco' or r['task']=='task1']
                if not any(r['dataset']==dataset for r in records):raise FileNotFoundError('Required historical cache absent: '+dataset)
                return records,audit
            with patch.object(self.l.a,'load_completed',side_effect=scoped_inventory):
                meta,x,raw,proof=self.l.load_pool(self.thesis,dataset)
            if dataset=='teco' and (set(meta.task)!={'task1'} or set(raw.task)!={'task1'}):
                raise ValueError('Historical significance analysis must use TeCo task 1 only')
            self.cache[dataset]=(meta,x,raw);self.sources[dataset]=proof
        return self.cache[dataset]
    def roster(self,family,target):
        root=self.root/family;meta,x,_=self.pool('zuco' if target in ['semantic_nouns','zuco_reading_task'] else 'teco')
        import experiment_review_followup as audit
        marker=read(root/'complete.json')
        audit.checked(root,f'targets/{target}/definition.json',marker)
        expected=None
        if family=='linguistic_targets':
            raw=self.pool('zuco' if target in ['semantic_nouns','zuco_reading_task'] else 'teco')[2]
            base=meta;vectors=x
            if target=='semantic_nouns':
                mask=base.task.eq('SR').to_numpy();base=base.loc[mask].reset_index(drop=True)
                vectors={k:v[mask] for k,v in vectors.items()};raw=raw[raw.task.eq('SR')]
            if target!='zuco_reading_task':base=self.l.attach(base,audit.saved_labels(root,'en' if target=='semantic_nouns' else 'fa'))
            source,_=self.l.source_tokens(raw)
            rebuilt,labels,*_=self.l.target_data(target,base,vectors,raw,source)
            expected=(rebuilt,labels)
        audit.checked_events(root,f'targets/{target}/events.csv.gz',marker,family,expected)
        definition=read(root/f'targets/{target}/definition.json')
        roster=pd.read_csv(root/f'targets/{target}/events.csv.gz',keep_default_na=False,dtype={'event_id':str})
        ix=pd.Index(meta.event_id).get_indexer(roster.event_id)
        if (ix<0).any() or roster.event_id.duplicated().any():raise ValueError('Historical target events missing or duplicated')
        table=meta.iloc[ix].reset_index(drop=True);features={k:v[ix] for k,v in x.items()}
        for column in ['subject','sentence_key','word_identity','sentence_position','onset_sample_sentence_0based']:
            if column in roster:
                if column not in ['word_identity'] and not table[column].astype(str).eq(roster[column].astype(str)).all():
                    # Numeric CSV values may differ only by integer-vs-float formatting.
                    try:equal=np.array_equal(pd.to_numeric(table[column]),pd.to_numeric(roster[column]))
                    except (ValueError,TypeError):equal=False
                    if not equal:raise ValueError('Historical event metadata differs: '+column)
                table[column]=roster[column].to_numpy()
        y=roster.target_code.to_numpy(int);classes=definition['classes']
        if len(table)!=definition['trials'] or {c:int((y==i).sum()) for i,c in enumerate(classes)}!=definition['class_counts']:
            raise ValueError('Historical target class/count mismatch')
        # Frozen advanced feature loader has no raw-EEG fallback.
        if target=='sentiment_binary' and family!='linguistic_targets':
            features.update({'advanced_'+k:v for k,v in self.t.advanced_binary(self.thesis,table).items()})
        return table,y,features,classes,dict(definition=definition,roster_sha256=sha256((root/f'targets/{target}/events.csv.gz').read_bytes()).hexdigest())
    def batches(self):
        variants=['fixed_eeg','selected_eeg','pre_control']
        for family,names in [('teco_other_targets',list(self.t.PLAN)),('teco_sentiment_unseen_readers',['sentiment_binary','neutral_nonneutral','sentiment_three_class']),
                             ('linguistic_targets',['pos','content_function','word_identity5','word_identity10','semantic_nouns','zuco_reading_task'])]:
            root=self.root/family;summary=verified_csv(root,'summary.csv')
            for name in names:
                table,y,x,classes,proof=self.roster(family,name)
                ref=reference_table(summary[summary.target.eq(name)],variants)
                yield Batch(family+'__'+name,'linguistic' if family=='linguistic_targets' else 'standard',name,table,y,x,classes,ref,conditions(ref),proof)
        yield from self.binary_batches()
        yield self.paired_batch()
        yield from self.control_batches()
        yield from self.numeric_batches()
    def binary_batches(self):
        meta,baseline,proof=self.initial.load_cached(self.thesis)
        y=meta.truth.eq('positive').to_numpy(int);classes=['negative','positive']
        frame=verified_csv(self.root/'teco_average40','scores.csv')
        frame=frame[frame.model.eq('logistic')&frame.feature.isin(['post','pre'])].copy()
        frame['variant']=frame.feature.map({'post':'fixed_eeg','pre':'pre_control'});frame['size']=frame.maximum_trials.map(lambda n:1 if int(n)==1 else 'max40')
        ref=reference_table(frame,['fixed_eeg','pre_control'],mode='split')
        yield Batch('initial_binary','initial','sentiment_binary',meta,y,baseline,classes,ref,conditions(ref),proof)
        cohort,base,counts=self.s.cohort(meta,baseline);cy=cohort.truth.eq('positive').to_numpy(int)
        root=self.root/'teco_spatial40';archive=self.root/'trial_archive_125hz';montage=pd.read_csv(archive/'teco_channel_regions.csv')
        post=np.empty((len(cohort),len(montage)),np.float32);pre=np.empty_like(post)
        for subject,g in cohort.groupby('subject',sort=True):
            folder=root/'channel_features'/subject;marker=read(folder/'complete.json');path=folder/'means.npz';checked(path,marker['sha256'])
            if marker['identity']['event_ids']!=g.event_id.tolist():raise ValueError('Spatial cohort ordering changed')
            with np.load(path,allow_pickle=False) as z:
                if z['event_id'].astype(str).tolist()!=g.event_id.tolist():raise ValueError('Spatial feature IDs changed')
                post[g.index]=z['post'];pre[g.index]=z['pre']
        x=self.s.spatial_features(post,pre,base,montage)
        frame=verified_csv(root,'scores.csv');keep=[k for k in x if k not in ['word_eye_control','dummy']]+['selected_region']
        ref={}
        for (size,variant),g in frame[frame.variant.isin(keep)].groupby(['size','variant']):
            ref[key('reader',size,variant)]=dict(observed=float(g.balanced_accuracy.mean()),test_examples=float(g.test_examples.mean()),reference=dict(regroupings=len(g)))
        yield Batch('spatial_binary','spatial','sentiment_binary',cohort,cy,x,classes,ref,conditions(ref),proof)
        root=self.root/'teco_classification_sweep';full={}
        for subject,g in cohort.groupby('subject',sort=True):
            folder=root/'features'/subject;marker=read(folder/'complete.json');path=folder/'vectors.npz';checked(path,marker['sha256'])
            with np.load(path,allow_pickle=False) as z:
                ix=pd.Index(z['event_id'].astype(str)).get_indexer(g.event_id)
                if (ix<0).any():raise ValueError('Sweep feature IDs missing')
                for k in z.files:
                    if k=='event_id':continue
                    v=z[k][ix]
                    if k not in full:full[k]=np.empty((len(cohort),v.shape[1]),np.float32)
                    full[k][g.index]=v
        full['nuisance']=base['nuisance'].astype(np.float32)
        for k in ['channels_224_304','regional_bins']:full['residual_'+k]=np.concatenate([full[k],full['nuisance']],axis=1)
        ref=reference_table(verified_csv(root,'summary.csv'),['fixed_reference','selected_eeg','pre_control'])
        yield Batch('sweep_binary','sweep','sentiment_binary',cohort,cy,full,classes,ref,conditions(ref),proof)
    def paired_batch(self):
        root=self.root/'experiment_review_followup';tables=[];xs=[];bs=[]
        meta,_,_=self.pool('teco')
        for subject in sorted(meta.subject.unique()):
            folder=root/'fixations/cache'/subject;marker=read(folder/'complete.json')
            for relative,sha in marker['checksums'].items():checked(root/relative,sha)
            table=pd.read_csv(folder/'pairs.csv.gz',keep_default_na=False)
            with np.load(folder/'features.npz',allow_pickle=False) as z:xs.append(z['post']);bs.append(z['pre'])
            tables.append(table)
        table=pd.concat(tables,ignore_index=True);x={'post':np.concatenate(xs),'pre':np.concatenate(bs)}
        x['metadata_four']=np.repeat(self.c.metadata_four(table)[:,None,:],2,axis=1)
        frame=verified_csv(root,'confirmed_fixation_results.csv')
        ref=reference_table(frame,['fixed_eeg','lda_eeg','pre_control','metadata_four'],variant='model')
        return Batch('paired_fixations','paired','confirmed_fixation_repetition',table,np.zeros(len(table),int),x,['first','second'],ref,conditions(ref),dict(pairs=len(table)))
    def control_batches(self):
        root=self.root/'experiment_review_followup';frame=verified_csv(root,'corrected_occurrence_controls.csv')
        frame=frame[frame.model.eq('metadata_four')&~frame.target.eq('repetition')]
        for target,g in frame.groupby('target',sort=True):
            if target.startswith('fixation_'):
                meta,_,_=self.pool('teco');meta=meta.copy();duration=pd.to_numeric(meta.first_fixation_duration_ms,errors='coerce')
                meta=meta[np.isfinite(duration)&duration.gt(0)].reset_index(drop=True);group=self.c.identities(meta)
                meta=meta[meta.groupby(group).subject.transform('nunique').ge(3)].reset_index(drop=True)
                median=meta.groupby(self.c.identities(meta)).first_fixation_duration_ms.transform(lambda s:pd.to_numeric(s).median())
                y=np.where(median<int(target.split('_')[1]),0,1);classes=['short_median','long_median']
            else:
                family='linguistic_targets' if target in ['pos','content_function','word_identity5','word_identity10','semantic_nouns','zuco_reading_task'] else 'teco_other_targets'
                meta,y,_,classes,_=self.roster(family,target)
            meta,y,x,conflicts=self.c.collapse(meta,y,classes)
            definition=read(root/f'controls/{target}/definition.json')
            if len(meta)!=definition['unique_occurrences'] or len(conflicts)!=definition['excluded_conflicting_occurrences']:
                raise ValueError('Independent control reconstruction differs: '+target)
            g=g.copy();g['variant']='metadata_four';ref=reference_table(g,['metadata_four'])
            yield Batch('control__'+target,'control',target,meta,y,{'metadata_four':x},classes,ref,conditions(ref),definition)
    def numeric_batches(self):
        root=self.root/'experiment_review_followup';frame=verified_csv(root,'eeg_numeric_predictions.csv');base,features,_=self.pool('teco')
        for target,g in frame.groupby('target',sort=True):
            value=pd.to_numeric(base[target],errors='coerce').to_numpy(float);keep=np.isfinite(value);meta=base.loc[keep].reset_index(drop=True);y=value[keep]
            refs={}
            for mode,gg in g.groupby('mode'):
                dummy=float(gg[gg.model.eq('dummy')].mean_absolute_error.iloc[0])
                for r in gg[~gg.model.eq('dummy')].to_dict('records'):
                    refs[key(mode,1,r['model'])]=dict(observed=dummy-float(r['mean_absolute_error']),test_examples=r['test_events'],reference=r)
            yield Batch('numeric__'+target,'numeric',target,meta,y,{k:v[keep] for k,v in features.items()},[],refs,conditions(refs),dict(target=target,primary='dummy MAE minus model MAE'))


class Statistic(float):
    def __new__(cls,value,number_evaluated_samples):
        result=super().__new__(cls,value);result.number_evaluated_samples=number_evaluated_samples;return result


def combine(cases):
    if len(cases)!=3:return np.inf
    cm=np.sum([r['confusion'] for r in cases],axis=0)
    return Statistic(np.mean(np.divide(cm.diagonal(),cm.sum(1))),int(cm.sum()))


def safe(fn):
    try:return fn()
    except ValueError:return None


def standard_condition(batch,y,mode,size,variants,modules):
    t,l,*_=modules;m=batch.meta;x=batch.features;n=len(batch.classes);size='max40' if size=='max40' else int(size)
    splitter=l.safe_splits if batch.kind=='linguistic' else t.split;score=l.limited_score if batch.kind=='linguistic' else t.score
    outer=splitter(m,y,np.arange(len(m)),mode,3,t.SEED);results={v:[] for v in variants}
    inputs=sorted(k for k in x if k not in ['metadata_control','pre_control'])
    for fi,(train,test,_) in enumerate(outer):
        inner=splitter(m,y,train,mode,2,t.SEED+100+fi)
        gs=[(t.membership(m,y,tr,size,t.SEED+fi*10+j),t.membership(m,y,te,size,t.SEED+fi*10+j+1000)) for j,(tr,te,_) in enumerate(inner)]
        candidates=[]
        def dev(inp,model):
            scores=[safe(lambda groups=g:score(m,y,x[inp],groups,model,n)) for g in gs]
            if all(r is not None for r in scores):candidates.append((combine(scores) if len(scores)==3 else _inner_ba(scores),inp,model))
        for inp in inputs:dev(inp,'lr_1')
        ranked=sorted(candidates,key=lambda r:(-r[0],r[1],r[2]))
        if not ranked:raise ValueError('No valid inner coverage')
        if 'selected_eeg' in variants:
            for inp in [r[1] for r in ranked[:3]]:
                for model in t.MODELS:
                    if model!='lr_1':dev(inp,model)
        winner=sorted(candidates,key=lambda r:(-r[0],r[1],r[2]))[0]
        gt=t.membership(m,y,train,size,t.SEED+fi+2000);ge=t.membership(m,y,test,size,t.SEED+fi+3000)
        fixed='advanced_channels_224_304' if 'advanced_channels_224_304' in x else 'regional_bins'
        for v in variants:
            inp,model=(winner[1],winner[2]) if v=='selected_eeg' else ('pre_control','lr_1') if v=='pre_control' else (fixed,'lr_1')
            result=safe(lambda:score(m,y,x[inp],(gt,ge),model,n))
            if result is not None:results[v].append(result)
    return {v:combine(items) for v,items in results.items()}


def _inner_ba(cases):
    cm=np.sum([r['confusion'] for r in cases],axis=0);return float(np.mean(cm.diagonal()/cm.sum(1)))


def initial_condition(batch,y,mode,size,variants,modules):
    t,_,_,_,initial,_,_=modules;meta=batch.meta.copy();meta['truth']=np.asarray(batch.classes)[y]
    column={'sentence':'sentence_key','word':'word_identity','reader':'subject'}[mode]
    folds,_=t.a.grouped_splits(meta.truth.to_numpy(),meta[column].astype(str).to_numpy())
    if mode=='word':folds,_=t.a.purge_overlapping_train(meta,meta.truth.to_numpy(),folds)
    rows={v:[] for v in variants};maximum=40 if size=='max40' else 1
    for fi,(train,test) in enumerate(folds):
        gt=initial.groups(meta,train,maximum,initial.SPEC['seed']+100*fi);ge=initial.groups(meta,test,maximum,initial.SPEC['seed']+100*fi+1)
        for v in variants:
            name='post' if v=='fixed_eeg' else 'pre';xt,yt=initial.average(batch.features[name],meta,gt);xe,ye=initial.average(batch.features[name],meta,ge)
            model=t.a.model_for('logistic',2);model.fit(xt,yt);pred=model.predict(xe)
            from sklearn.metrics import confusion_matrix
            rows[v].append(dict(confusion=confusion_matrix(ye,pred,labels=batch.classes)))
    return {v:combine(rs) for v,rs in rows.items()}


def spatial_condition(batch,y,mode,size,variants,modules):
    _,_,_,_,_,s,_=modules;size=int(size);m=batch.meta;x=batch.features;values={v:[] for v in variants}
    folds=s.z.grouped_folds(y,m.subject.to_numpy())
    for repeat in range(1 if size==1 else s.SPEC['regroupings40']):
        seed=s.SPEC['seed']+repeat*10000;cases={v:[] for v in variants}
        for fi,(train,test) in enumerate(folds):
            gt=s.memberships(m,y,train,size,seed+fi);ge=s.memberships(m,y,test,size,seed+100+fi)
            for v in variants:
                inp='region_'+s.select_region(m,y,x,train,size,seed+1000+fi*10)[0] if v=='selected_region' else v
                model=s.estimator();model.fit(s.averaged(x[inp],gt),y[gt[:,0]]);pred=model.predict(s.averaged(x[inp],ge))
                from sklearn.metrics import confusion_matrix
                cases[v].append(dict(confusion=confusion_matrix(y[ge[:,0]],pred,labels=[0,1])))
        for v in variants:values[v].append(combine(cases[v]))
    return {v:Statistic(np.mean(rs),float(np.mean([r.number_evaluated_samples for r in rs]))) for v,rs in values.items()}


def sweep_condition(batch,y,mode,size,variants,modules):
    *_,sw=modules;size=int(size);m=batch.meta;x=batch.features;results={v:[] for v in variants}
    outer=sw.folds(m,y,np.arange(len(m)),mode,3,sw.SEED);inputs=sorted(k for k in x if k not in ['nuisance','pre_control'])
    for fi,(train,test,_) in enumerate(outer):
        inner=sw.folds(m,y,train,mode,2,sw.SEED+fi+100)
        def group(tr,te,seed):return sw.memberships(m,y,tr,size,seed),sw.memberships(m,y,te,size,seed+100)
        gs=[group(tr,te,sw.SEED+fi*100+j) for j,(tr,te,_) in enumerate(inner)];candidates=[]
        def dev(inp,model):
            cases=[safe(lambda groups=g:sw.score_one(m,y,x[inp],groups,model,inp.startswith('residual_'),False)) for g in gs]
            if all(r is not None for r in cases):candidates.append((_inner_ba(cases),inp,model))
        for inp in inputs:dev(inp,'lr_1')
        ranked=sorted(candidates,key=lambda r:(-r[0],r[1]))
        if not ranked:raise ValueError('No valid inner cases')
        if 'selected_eeg' in variants:
            for inp in [r[1] for r in ranked[:3]]:
                for model in sw.MODELS:
                    if model!='lr_1':dev(inp,model)
        winner=sorted(candidates,key=lambda r:(-r[0],r[1],r[2]))[0];gt,ge=group(train,test,sw.SEED+1000+fi)
        for v in variants:
            inp,model=(winner[1],winner[2]) if v=='selected_eeg' else ('pre_control','lr_1') if v=='pre_control' else ('channels_224_304','lr_1')
            r=safe(lambda:sw.score_one(m,y,x[inp],(gt,ge),model,inp.startswith('residual_')))
            if r is not None:results[v].append(r)
    return {v:combine(rs) for v,rs in results.items()}


def control_condition(batch,y,mode,size,variants,modules):
    _,_,c,*_=modules;m=batch.meta;folds=c.standalone_folds(m,y,mode);size='max40' if size=='max40' else int(size);truth=[];pred=[]
    for fi,(train,test) in enumerate(folds):
        gt=c.independent_groups(y,train,size,c.SEED+fi);ge=c.independent_groups(y,test,size,c.SEED+100+fi)
        r=c.score_control(batch.features['metadata_four'],y,gt,ge,batch.classes,'metadata_four');truth.extend(r['truth']);pred.extend(r['prediction'])
    from sklearn.metrics import balanced_accuracy_score
    return {'metadata_four':Statistic(balanced_accuracy_score(truth,pred),len(truth))}


def paired_condition(batch,y,mode,size,variants,modules,seed=None):
    _,_,c,f,*_=modules;m=batch.meta;post=batch.features['post'];pre=batch.features['pre']
    if seed is not None:post,pre=swap_pairs(m,post,pre,seed)
    size='max40' if size=='max40' else int(size);folds=f.pair_folds(m,mode);out={}
    from sklearn.metrics import balanced_accuracy_score
    for v in variants:
        X=pre if v=='pre_control' else batch.features['metadata_four'] if v=='metadata_four' else post
        model='lda' if v=='lda_eeg' else 'lr_1';truth=[];pred=[]
        for fi,(tr,te) in enumerate(folds):
            gt=f.pair_groups(m,tr,size,c.SEED+fi);ge=f.pair_groups(m,te,size,c.SEED+100+fi);r=f.score_pairs(X,gt,ge,model);truth.extend(r['truth']);pred.extend(r['prediction'])
        out[v]=Statistic(balanced_accuracy_score(truth,pred),len(truth))
    return out


def numeric_condition(batch,y,mode,size,variants,modules):
    _,_,c,*_=modules;folds=c.numeric_folds(batch.meta,y,mode);out={}
    from sklearn.metrics import mean_absolute_error
    dummy=[c.regression_score(batch.features['regional_bins'],y,tr,te,'dummy') for tr,te,_ in folds]
    truth=np.concatenate([r['truth'] for r in dummy]);dp=np.concatenate([r['prediction'] for r in dummy]);baseline=mean_absolute_error(truth,dp)
    for v in variants:
        model='ridge1' if v=='pre_ridge1' else v;X=batch.features['pre_control' if v=='pre_ridge1' else 'regional_bins']
        cases=[c.regression_score(X,y,tr,te,model) for tr,te,_ in folds]
        pred=np.concatenate([r['prediction'] for r in cases]);out[v]=Statistic(baseline-mean_absolute_error(truth,pred),len(truth))
    return out


def evaluate_batch(batch,y,modules,active=None,seed=None):
    evaluator={'standard':standard_condition,'linguistic':standard_condition,'initial':initial_condition,'spatial':spatial_condition,
               'sweep':sweep_condition,'control':control_condition,'paired':paired_condition,'numeric':numeric_condition}[batch.kind]
    result={};failures={}
    for mode,size,variants in batch.conditions:
        variants=[v for v in variants if active is None or key(mode,size,v) in active]
        if not variants:continue
        print(f'  {batch.name}: {mode}, average={size}, {len(variants)} statistics',flush=True)
        try:
            with warnings.catch_warnings(),redirect_stdout(StringIO()):
                warnings.simplefilter('ignore')
                out=evaluator(batch,y,mode,size,variants,modules,seed=seed) if batch.kind=='paired' else evaluator(batch,y,mode,size,variants,modules)
            for v in variants:result[key(mode,size,v)]=out.get(v,np.inf)
        except ValueError as error:
            # A failed null fit is counted as exceeding the observed statistic,
            # NOT dropped/replaced by another draw. This can only increase p.
            for v in variants:result[key(mode,size,v)]=np.inf;failures[key(mode,size,v)]=str(error)
    return result,failures


def family_kind(kind,variant):
    if variant=='pre_control' or variant=='pre_ridge1':return 'pre_onset_diagnostic'
    if kind=='control' or variant=='metadata_four':return 'independent_or_paired_non_eeg'
    if kind=='numeric':return 'eeg_regression'
    return 'eeg_classification'


def report(store,records,planned,final=False):
    rows=[]
    for rec in records:
        r={k:v for k,v in rec.items() if k!='null'}
        if r.get('status')=='testing':r.update(mc_result(r['observed'],rec['null'],planned))
        else:r.update(p_mc=None,p_for_correction=1.)
        rows.append(r)
    frame=pd.DataFrame(rows)
    if len(frame):
        frame['q_bh']=1.;frame['p_holm']=1.
        for _,g in frame.groupby('test_family'):
            frame.loc[g.index,'q_bh']=adjust(g.p_for_correction.to_numpy(),'bh')
            frame.loc[g.index,'p_holm']=adjust(g.p_for_correction.to_numpy(),'holm')
        complete=frame.status.eq('complete')
        frame['marker']=np.where(complete&frame.q_bh.lt(.05),'FDR significant',
            np.where(complete&frame.p_mc.lt(.05),'raw p<.05 (exploratory)',
            np.where(frame.status.eq('early_stop_not_significant')|(complete&frame.p_mc.ge(.05)),'not significant','not tested / incomplete')))
        if not final:frame['marker']='provisional — run unfinished'
        frame['report_final']=bool(final)
        store.write('significance_results.csv',frame.to_csv(index=False).encode(),replace=True)
    return frame


def record_protocol(store,identity):
    """Allow only the two audited compatibility repairs, retaining checkpoints."""
    path=store.root/'protocol.json'
    if not path.exists() or read(path)==identity:
        store.json('protocol.json',identity);return identity
    old=read(path)
    unchanged={k:v for k,v in old.items() if k!='code_sha256'}=={k:v for k,v in identity.items() if k!='code_sha256'}
    core_unchanged=old.get('code_sha256',{}).get('v9_significance_core.py')==identity['code_sha256']['v9_significance_core.py']
    if unchanged and core_unchanged and old.get('code_sha256',{}).get('v9_significance.py')==REFERENCE_PARSER_SCRIPT_SHA256:
        if (store.root/'complete.json').exists():raise ValueError('Reference-parser repair requires review of a previously finalized run')
        store.json('protocol_revisions/numeric_reference_parser_fix.json',dict(previous=old,replacement=identity,
            reason='Parse valid numeric-string reference scores in mixed blank/numeric CSV columns. No feature/model/split/averaging/null/statistic change; reuse original computational signatures and completed draws. Corrected references are separately audited.'))
        print('KEEP prior fits and null draws; numeric-reference parser repair recorded. No feature/model/split changes.',flush=True)
        return old
    expected=(old.get('code_sha256',{}).get('v9_significance.py')==FAILED_LOADER_SCRIPT_SHA256 and
              old.get('code_sha256',{}).get('v9_significance_core.py')==identity['code_sha256']['v9_significance_core.py'])
    # This failure occurred while loading the first roster, before yielding any
    # batch. Never loosen provenance or silently mix computed results with code.
    scientific_files=any(any((store.root/name).rglob('*')) for name in ['batches','observed','observed_conditions','null','null_schemes'])
    if not unchanged or not expected or scientific_files or (store.root/'complete.json').exists():
        raise ValueError('Changed significance protocol; refusing to mix checkpoints. The loader repair can migrate only a run that failed before fitting.')
    store.json('protocol_revisions/pre_fitting_loader_fix.json',dict(previous=old,replacement=identity,
        reason='Pinned loader accepts two arguments; scope its archive inventory to TeCo task1 before calling. No scientific fits or permutations existed. Hypotheses, features, labels, models and statistics unchanged.'))
    store.json('protocol.json',identity,replace=True)
    print('REPAIRED PRE-FITTING LOADER CHECKPOINT: retained hypothesis inventory; no EEG/features or computed results deleted.',flush=True)
    return identity


def record_inventory(store,records):
    effective=[{k:v for k,v in r.items() if k!='null'} for r in records]
    path=store.root/'hypothesis_inventory.json'
    if path.exists() and read(path)!=effective:
        if not (store.root/'protocol_revisions/numeric_reference_parser_fix.json').is_file():raise ValueError('Hypothesis inventory changed')
        old=read(path)
        if len(old)!=len(effective):raise ValueError('Hypothesis count changed during reference repair')
        changes=[]
        fields={'reference_statistic','reference_number_evaluated_samples'}
        for a,b in zip(old,effective):
            if {k:v for k,v in a.items() if k not in fields}!={k:v for k,v in b.items() if k not in fields}:
                raise ValueError('Hypothesis identity/settings changed during reference repair')
            if a['reference_statistic']!=b['reference_statistic']:
                if a['reference_statistic'] is not None or not isinstance(b['reference_statistic'],(int,float)) or not np.isfinite(b['reference_statistic']):
                    raise ValueError('A previously valid reference score changed')
                if any((store.root/'null'/b['batch']).glob('*.npz')):
                    raise ValueError('A restored reference has existing null chunks; review missing test slots before reuse')
                changes.append(dict(test_id=b['test_id'],old_reference=None,corrected_reference=b['reference_statistic']))
            if a.get('reference_number_evaluated_samples')!=b.get('reference_number_evaluated_samples'):
                if reference_number(a.get('reference_number_evaluated_samples'))!=b.get('reference_number_evaluated_samples'):
                    raise ValueError('Evaluated-sample count changed, beyond numeric-string normalization')
                changes.append(dict(test_id=b['test_id'],old_count=a.get('reference_number_evaluated_samples'),corrected_count=b.get('reference_number_evaluated_samples')))
        store.json('reference_repairs/numeric_scores.json',dict(original_inventory_sha256=sha256(path.read_bytes()).hexdigest(),changes=changes))
    else:store.json('hypothesis_inventory.json',effective)
    store.json('effective_hypothesis_inventory.json',effective)


def run(args):
    from importlib.metadata import version
    modules=historical(args.historical_root);store=Checkpoints(args.output,args.budget_bytes-100_000)
    if args.free_drive_bytes<max(0,args.budget_bytes-store.used):raise OSError('Insufficient verified free Drive space for the 50 MB capped results')
    identity=dict(version=VERSION,base_revision=BASE_REVISION,permutations=args.permutations,
        alpha=.05,seed=args.seed,minimum_blocks=args.minimum_blocks,
        scientific_versions={name:version(name) for name in ['numpy','pandas','scipy','scikit-learn']},
        code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('v9_significance_core.py')]},
        null='whole sentence label vectors within equal eligible-length strata; reader/sentence label blocks for reader ID; whole task recordings within reader for task; source-sentence pair swaps for first/second',
        families=['eeg_classification','pre_onset_diagnostic','independent_or_paired_non_eeg','eeg_regression'],
        primary='BA; numeric dummy-MAE minus model-MAE; F1/other metrics descriptive',
        conservative_failures='null fit unavailable => +infinity; never discarded',
        interpretation='exploratory under declared block-exchangeability assumptions, not independent confirmation, sentiment specificity or causal evidence')
    import fcntl,tempfile
    lock=(Path(tempfile.gettempdir())/('v9-significance-'+digest(str(args.output))[:16]+'.lock')).open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity=record_protocol(store,identity)
    if (store.root/'complete.json').is_file():
        marker=read(store.root/'complete.json')
        if marker.get('status')!='completed' or not marker.get('checksums'):raise ValueError('Invalid final significance marker')
        for relative,expected in marker['checksums'].items():checked(store.root/relative,expected)
        print('KEEP VERIFIED COMPLETE SIGNIFICANCE RESULTS: no feature reloads or refits.',flush=True);return
    pools=Pools(args.thesis_root,modules);records=inventory(pools.root,modules);started=time.monotonic()
    record_inventory(store,records)
    by_id={r['test_id']:r for r in records}
    print(f'PLAN: {len(records)} primary statistics; {len(set(r["batch"] for r in records))} batches; {args.permutations} null draws maximum per test. Selected models are reselected. This can take multiple sessions.',flush=True)
    report(store,records,args.permutations)
    for bi,batch in enumerate(pools.batches(),1):
        print(f'BEGIN BATCH {bi}: {batch.name}; {len(batch.meta)} saved rows; no EEG reads',flush=True)
        keys=sorted(batch.reference);signature=digest(dict(protocol=identity,batch=batch.name,reference=legacy_reference(batch.reference),
            event_ids=batch.meta.event_id.astype(str).tolist(),labels=batch.y.tolist(),provenance=batch.provenance,
            features={k:dict(shape=v.shape,dtype=str(v.dtype),sha256=sha256(np.ascontiguousarray(v).tobytes()).hexdigest()) for k,v in sorted(batch.features.items())}))
        store.json(f'batches/{batch.name}.json',dict(signature=signature,keys=keys,provenance=batch.provenance))
        observed_path=store.root/f'observed/{batch.name}.json'
        if observed_path.exists():observed=read(observed_path)
        else:
            observed={}
            for mode,size,variants in batch.conditions:
                relative=f'observed_conditions/{batch.name}/{mode}__{size}.json';path=store.root/relative
                if path.exists():part=read(path)
                else:
                    values,failures=evaluate_batch(batch,batch.y,modules,{key(mode,size,v) for v in variants})
                    part={k:dict(value=float(v),number_evaluated_samples=getattr(v,'number_evaluated_samples',None),
                        failure=failures.get(k,'')) for k,v in values.items()}
                    store.json(relative,part)
                observed.update(part)
            store.json(f'observed/{batch.name}.json',observed)
        local=[]
        for k in keys:
            mode,size,v=k.split('__');ref=batch.reference[k]['observed'];item=observed.get(k,{})
            value=item.get('value');value=np.inf if value is None else float(value)
            count=item.get('number_evaluated_samples');expected=batch.reference[k].get('test_examples')
            count_ok=isinstance(count,(int,float)) and isinstance(expected,(int,float)) and abs(count-expected)<1e-8
            valid=ref is not None and np.isfinite(value) and abs(ref-value)<=1e-8 and count_ok
            status='testing' if valid else 'not_tested_original_unavailable' if ref is None else 'not_tested_baseline_mismatch'
            r=by_id[batch.name+'__'+k]
            if r['reference_statistic']!=ref:raise ValueError('Baseline differs from frozen hypothesis inventory')
            r.update(observed=float(value) if np.isfinite(value) else None,number_evaluated_samples=count,
                     status=status,reason=item.get('failure','') if not valid else '')
            if status=='not_tested_baseline_mismatch':r['reason']+=f' Original score/count must both match; expected {ref}/{expected}, reconstructed {value}/{count}.'
            local.append(r)
        if any(r['status']=='testing' for r in local):
            try:
                randomizer=(None if batch.kind=='paired' else ReaderLabels(batch.meta,batch.y,args.minimum_blocks) if batch.target=='reader_identity'
                    else TaskLabels(batch.meta,batch.y,args.minimum_blocks) if batch.target=='zuco_reading_task'
                    else BlockLabels(batch.meta,batch.y,batch.target,args.minimum_blocks))
                if randomizer is None and batch.meta[['dataset','task','sentence_key']].drop_duplicates().shape[0]<args.minimum_blocks:
                    raise ValueError('Too few source-sentence blocks for paired swaps')
                description=dict(scheme='source_sentence_first_second_pair_swaps',blocks=batch.meta.sentence_key.nunique()) if randomizer is None else randomizer.description
                store.json(f'null_schemes/{batch.name}.json',description)
            except ValueError as error:
                for r in local:
                    if r['status']=='testing':r['status']='not_tested_no_exchangeable_blocks';r['reason']=str(error)
                report(store,records,args.permutations);continue
            for pi in range(args.permutations):
                active={k for k,r in zip(keys,local) if r['status']=='testing' and mc_result(r['observed'],r['null'],args.permutations)['status']=='incomplete'}
                if not active:break
                existing=store.load_draw(batch.name,pi,len(keys))
                if existing is None:
                    seed=args.seed+int(digest(batch.name)[:8],16)+pi
                    y=batch.y if randomizer is None else randomizer.draw(seed)
                    values,failed=evaluate_batch(batch,y,modules,active,seed)
                    scores=np.asarray([values.get(k,np.nan) for k in keys],float)
                    flags=np.asarray([k in failed or np.isinf(values.get(k,np.nan)) for k in keys],bool)
                    store.save_draw(batch.name,pi,scores,flags)
                else:scores,flags=existing
                for j,r in enumerate(local):
                    if not np.isnan(scores[j]):r['null'].append(float(scores[j]));r['null_fit_failures']+=int(flags[j])
                print(f'SAVED {batch.name}: permutation {pi+1}/{args.permutations}; {len(active)} active statistics; new results {store.used/1e6:.2f} MB',flush=True)
                report(store,records,args.permutations)
                if time.monotonic()-started>args.max_hours*3600:
                    store.json('run_status.json',dict(status='checkpointed_time_limit',batch=batch.name,permutation=pi+1),replace=True)
                    print('Time limit reached. Rerun this SAME notebook to resume; completed null draws will not refit.',flush=True);return
        report(store,records,args.permutations)
    if any(r['status']=='pending' for r in records):raise ValueError('Some planned batches were not visited; no final significance labels issued')
    frame=report(store,records,args.permutations,final=True)
    store.json('run_status.json',dict(status='completed',tests=len(frame)),replace=True)
    store.json('complete.json',dict(status='completed',tests=len(frame),rows_by_status=frame.status.value_counts().to_dict(),
        checksums={name:sha256((store.root/name).read_bytes()).hexdigest() for name in ['significance_results.csv','hypothesis_inventory.json','effective_hypothesis_inventory.json','protocol.json']},
        note='Only complete, baseline-reproduced tests can be marked significant. Other rows remain explicitly untested.'),replace=True)
    print('V9 SIGNIFICANCE FINISHED:',args.output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--thesis-root',required=True,type=Path);p.add_argument('--historical-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--free-drive-bytes',required=True,type=int)
    p.add_argument('--permutations',type=int,default=999);p.add_argument('--seed',type=int,default=20261201)
    p.add_argument('--minimum-blocks',type=int,default=10);p.add_argument('--budget-bytes',type=int,default=50_000_000)
    p.add_argument('--max-hours',type=float,default=10.);args=p.parse_args()
    if args.permutations<99 or args.budget_bytes>50_000_000 or args.minimum_blocks<10:raise ValueError('Require >=99 permutations, >=10 exchangeable blocks, and <=50 MB output cap')
    if not args.thesis_root.is_dir():raise FileNotFoundError(args.thesis_root)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):run(args)


if __name__=='__main__':main()
