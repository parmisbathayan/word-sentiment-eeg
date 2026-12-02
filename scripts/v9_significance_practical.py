#!/usr/bin/env python3
"""Three CPU workers: original preset models plus prespecified averaged selection tests."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import json, sys, time, warnings
import numpy as np
import pandas as pd
import v9_significance as v
from v9_significance_core import Checkpoints, digest, finite, mc_result, adjust

VERSION='v9_practical_199_v1'
B=199
SEED=20261201
MIN_BLOCKS=10


def choose_plan(records):
    """Coverage-only scope, frozen before null draws; never choose by score size."""
    out=[{k:x for k,x in r.items() if k!='null'} for r in records]
    selected={}
    for batch in sorted({r['batch'] for r in out}):
        rows=[r for r in out if r['batch']==batch and r['reference_statistic'] is not None]
        if not rows:continue
        target=rows[0]['target']
        if batch.startswith('teco_other_targets__') and target not in ['reader_identity','fixation_200']:continue
        mode='sentence' if target=='reader_identity' or target.startswith('word_identity') else 'reader'
        if batch=='spatial_binary':mode='reader'
        variants=['selected_region'] if batch=='spatial_binary' else ['selected_eeg']
        for size in ['40','max40','10']:
            match=[r for r in rows if r['variant'] in variants and r['mode']==mode and r['size']==size]
            if match:
                selected.update({r['test_id']:True for r in match});break
    for r in out:
        is_selected=r['variant'] in ['selected_eeg','selected_region']
        r['scope']=('not_available' if r['reference_statistic'] is None else
            'descriptive_only' if (is_selected and r['test_id'] not in selected) or
            (r['batch'].startswith('numeric__') and r['variant'] not in ['ridge1','pre_ridge1']) else
            'nested_selection' if is_selected else 'preset')
        r['scope_reason']=('Original procedure unavailable' if r['scope']=='not_available' else
            'Runtime scope: selected models tested only in one averaged primary holdout per target; numeric primary is Ridge C-equivalent alpha=1 plus pre-onset control.' if r['scope']=='descriptive_only' else '')
    # Conditions stay together: fixed/pre share split/group computation; nested work is weighted more heavily.
    jobs={}
    for r in out:
        if r['scope'] in ['preset','nested_selection']:
            jobs.setdefault((r['batch'],r['mode'],r['size']),[]).append(r)
    def cost(rows):
        r=rows[0];single=r['size']=='1';nested=any(x['scope']=='nested_selection' for x in rows)
        return (60 if nested else 0)+(12 if single else 2)*len(rows)+(15 if r['batch']=='spatial_binary' else 0)
    loads=[0,0,0]
    for job,rows in sorted(jobs.items(),key=lambda p:(-cost(p[1]),p[0])):
        worker=min(range(3),key=lambda i:(loads[i],i));loads[worker]+=cost(rows)
        for r in rows:r['worker']=worker+1
    for r in out:r.setdefault('worker',0)
    return out


def fast_standard(batch,y,mode,size,variants,modules):
    """No inner search for a preset model. Original outer folds/groups/scorer unchanged."""
    t,l,*_=modules;m=batch.meta;n=len(batch.classes);x=batch.features
    size='max40' if size=='max40' else int(size)
    splitter=l.safe_splits if batch.kind=='linguistic' else t.split
    score=l.limited_score if batch.kind=='linguistic' else t.score
    results={name:[] for name in variants}
    fixed='advanced_channels_224_304' if 'advanced_channels_224_304' in x else 'regional_bins'
    for fi,(train,test,_) in enumerate(splitter(m,y,np.arange(len(m)),mode,3,t.SEED)):
        gt=t.membership(m,y,train,size,t.SEED+fi+2000);ge=t.membership(m,y,test,size,t.SEED+fi+3000)
        for name in variants:
            inp='pre_control' if name=='pre_control' else fixed
            result=v.safe(lambda:score(m,y,x[inp],(gt,ge),'lr_1',n))
            if result is not None:results[name].append(result)
    return {name:v.combine(cases) for name,cases in results.items()}


def fast_sweep(batch,y,mode,size,variants,modules):
    *_,sw=modules;m=batch.meta;x=batch.features;size=int(size);results={name:[] for name in variants}
    for fi,(train,test,_) in enumerate(sw.folds(m,y,np.arange(len(m)),mode,3,sw.SEED)):
        seed=sw.SEED+1000+fi;gt=sw.memberships(m,y,train,size,seed);ge=sw.memberships(m,y,test,size,seed+100)
        for name in variants:
            inp='pre_control' if name=='pre_control' else 'channels_224_304'
            result=v.safe(lambda:sw.score_one(m,y,x[inp],(gt,ge),'lr_1',False))
            if result is not None:results[name].append(result)
    return {name:v.combine(cases) for name,cases in results.items()}


def evaluate(batch,y,mode,size,variants,modules,seed=None):
    original={'standard':v.standard_condition,'linguistic':v.standard_condition,'initial':v.initial_condition,
        'sweep':v.sweep_condition,'spatial':v.spatial_condition,'paired':v.paired_condition,
        'control':v.control_condition,'numeric':v.numeric_condition}[batch.kind]
    result={};failed={}
    # Do not spend an outer refit twice when selected is also being evaluated.
    for names in [variants]:
        fn=(fast_standard if batch.kind in ['standard','linguistic'] else fast_sweep if batch.kind=='sweep' else original)
        if any(n in names for n in ['selected_eeg','selected_region']):fn=original
        try:
            with warnings.catch_warnings(),redirect_stdout(StringIO()):
                warnings.simplefilter('ignore')
                values=fn(batch,y,mode,size,names,modules,seed=seed) if batch.kind=='paired' else fn(batch,y,mode,size,names,modules)
            for name in names:
                result[name]=values.get(name,np.inf)
                if not np.isfinite(result[name]):failed[name]='Unavailable null coverage'
        except ValueError as error:
            for name in names:result[name]=np.inf;failed[name]=str(error)
    return result,failed


def load_batch(pools,name):
    if name.startswith(('teco_other_targets__','teco_sentiment_unseen_readers__','linguistic_targets__')):
        family,target=name.split('__');m,y,x,classes,proof=pools.roster(family,target)
        frame=v.verified_csv(pools.root/family,'summary.csv')
        ref=v.reference_table(frame[frame.target.eq(target)],['fixed_eeg','selected_eeg','pre_control'])
        return v.Batch(name,'linguistic' if family=='linguistic_targets' else 'standard',target,m,y,x,classes,ref,v.conditions(ref),proof)
    if name in ['initial_binary','spatial_binary','sweep_binary']:source=pools.binary_batches()
    elif name=='paired_fixations':return pools.paired_batch()
    elif name.startswith('control__'):source=pools.control_batches()
    elif name.startswith('numeric__'):source=pools.numeric_batches()
    else:raise ValueError('Unknown batch: '+name)
    for b in source:
        if b.name==name:return b
    raise ValueError('Historical batch absent: '+name)


def source_identity(batch):
    return dict(batch=batch.name,reference=v.legacy_reference(batch.reference),
        event_ids=batch.meta.event_id.astype(str).tolist(),labels=batch.y.tolist(),provenance=batch.provenance,
        features={k:dict(shape=x.shape,dtype=str(x.dtype),sha256=sha256(np.ascontiguousarray(x).tobytes()).hexdigest()) for k,x in sorted(batch.features.items())})


def old_cache(old,batch,source):
    """Read only; reuse only precisely compatible historical protocol/source signatures."""
    if not (old/'protocol.json').is_file() or not (old/f'batches/{batch.name}.json').is_file():return None
    protocol=v.read(old/'protocol.json')
    expected={'seed':SEED,'minimum_blocks':MIN_BLOCKS,'base_revision':v.BASE_REVISION,'permutations':999}
    if any(protocol.get(k)!=value for k,value in expected.items()):return None
    hashes=protocol.get('code_sha256',{})
    if hashes.get('v9_significance.py')!=v.REFERENCE_PARSER_SCRIPT_SHA256:return None
    if hashes.get('v9_significance_core.py')!=sha256(Path(v.__file__).with_name('v9_significance_core.py').read_bytes()).hexdigest():return None
    from importlib.metadata import version
    if protocol.get('scientific_versions')!={n:version(n) for n in ['numpy','pandas','scipy','scikit-learn']}:return None
    marker=v.read(old/f'batches/{batch.name}.json')
    if marker['signature']!=digest(dict(protocol=protocol,**source)) or marker['keys']!=sorted(batch.reference):return None
    return Checkpoints(old),marker['keys']


def identity(plan):
    from importlib.metadata import version
    return dict(version=VERSION,permutations=B,seed=SEED,minimum_blocks=MIN_BLOCKS,base_revision=v.BASE_REVISION,
        plan_sha256=digest(plan),code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(v.__file__),Path(v.__file__).with_name('v9_significance_core.py')]},
        scientific_versions={n:version(n) for n in ['numpy','pandas','scipy','scikit-learn']},
        preset='Original outer refits, splits, purge and averaging. Unused inner searches omitted.',
        selected='One averaged primary holdout per target, by coverage only. Full input/model reselection under every null.',
        inference='Exploratory block-exchangeability association; BA primary, macro-F1 descriptive. Numeric MAE gain versus dummy.',
        null_failures='Unavailable null fits count as +infinity; never discarded.',
        correction='Global original hypothesis families, including untested rows as p=1; only final after merge.')


def summarize(rows):
    """No p-values from incomplete draws; uncertainty is Monte Carlo, not effect CI."""
    from scipy.stats import beta
    output=[]
    for row in rows:
        r={k:x for k,x in row.items() if k!='null'}
        r.setdefault('p_mc',None);r.setdefault('p_for_correction',1.)
        if r.get('status')=='testing':
            r.update(mc_result(r['observed'],row['null'],B))
            if r['status']=='complete':
                k=r['exceedances'];lo=0. if k==0 else float(beta.ppf(.025,k,B-k+1))
                hi=1. if k==B else float(beta.ppf(.975,k+1,B-k))
                r.update(mc_tail_ci_low=lo,mc_tail_ci_high=hi,mc_threshold_uncertain=bool(lo<=.05<=hi))
        output.append(r)
    return output


def save_table(store,rows):
    frame=pd.DataFrame(summarize(rows));store.write('results.csv',frame.to_csv(index=False).encode(),replace=True)
    return frame


def save_state(store,job,observed,scores,failures,done,imported):
    text=json.dumps(finite(observed),sort_keys=True,allow_nan=False)
    checksum=sha256(text.encode()+scores.tobytes()+failures.tobytes()+done.tobytes()+imported.tobytes()).hexdigest()
    buf=BytesIO();np.savez_compressed(buf,observed=np.array(text),checksum=np.array(checksum),
        scores=scores,failures=failures,done=done,imported=imported)
    store.write('states/'+job+'.npz',buf.getvalue(),replace=True)


def load_state(path,shape):
    with np.load(path,allow_pickle=False) as z:
        text=str(z['observed']);scores=z['scores'];flags=z['failures'];done=z['done'];imported=z['imported']
        checksum=sha256(text.encode()+scores.tobytes()+flags.tobytes()+done.tobytes()+imported.tobytes()).hexdigest()
        if checksum!=str(z['checksum']):raise ValueError('State checksum differs')
    if any(a.shape!=shape for a in [scores,flags,done,imported]):raise ValueError('State shape differs')
    if done.dtype!=bool or flags.dtype!=bool or imported.dtype!=bool or np.isnan(scores[done]).any():raise ValueError('Invalid state slots')
    return json.loads(text),scores,flags,done,imported


def run(args):
    modules=v.historical(args.historical_root);pools=v.Pools(args.thesis_root,modules)
    plan=choose_plan(v.inventory(pools.root,modules));protocol=identity(plan)
    store=Checkpoints(args.output/f'part{args.part}',14_000_000)
    if args.free_drive_bytes<max(0,14_000_000-store.used):raise OSError('Need at most 14 MB free per worker')
    import fcntl,tempfile
    lock=(Path(tempfile.gettempdir())/('v9-practical-'+digest(str(store.root))[:16]+'.lock')).open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    store.json('protocol.json',protocol);store.json('plan.json',plan)
    if (store.root/'complete.json').exists():
        verify_complete(store.root);print('KEEP verified completed part',args.part,flush=True);return
    rows=[dict(r,null=[],status='pending') for r in plan if r['worker']==args.part]
    jobs={}
    for r in rows:jobs.setdefault((r['batch'],r['mode'],r['size']),[]).append(r)
    started=time.monotonic();batch=None;randomizer=None;old=None
    print(f'PART {args.part}/3: {len(jobs)} conditions, {len(rows)} statistics; {B} null draws maximum; CPU; no EEG extraction.',flush=True)
    for ji,((name,mode,size),local) in enumerate(jobs.items(),1):
        job=name+'__'+mode+'__'+size;variants=[r['variant'] for r in local]
        print(f'CONDITION {ji}/{len(jobs)}: {name}, {mode}, average={size}',flush=True)
        if batch is None or batch.name!=name:
            batch=load_batch(pools,name);source=source_identity(batch)
            store.json(f'sources/{name}.json',dict(sha256=digest(source),provenance=batch.provenance))
            old=old_cache(args.old_output,batch,source)
            print('Historical null cache: '+('verified compatible; completed draws can be reused' if old else 'no compatible saved draws; old files remain untouched'),flush=True)
            try:
                randomizer=(None if batch.kind=='paired' else v.ReaderLabels(batch.meta,batch.y,MIN_BLOCKS) if batch.target=='reader_identity'
                    else v.TaskLabels(batch.meta,batch.y,MIN_BLOCKS) if batch.target=='zuco_reading_task' else v.BlockLabels(batch.meta,batch.y,batch.target,MIN_BLOCKS))
                if randomizer is None and batch.meta[['dataset','task','sentence_key']].drop_duplicates().shape[0]<MIN_BLOCKS:raise ValueError('Too few source-sentence blocks')
                description=dict(scheme='source_sentence_first_second_pair_swaps') if randomizer is None else randomizer.description
                randomizer_error='';store.json(f'null_schemes/{name}.json',description)
            except ValueError as error:randomizer_error=str(error)
        shape=(B,len(local));path=store.root/f'states/{job}.npz'
        if path.is_file():
            observed,scores,flags,done,imported=load_state(path,shape)
        else:
            values,failed=evaluate(batch,batch.y,mode,size,variants,modules)
            observed={n:dict(value=finite(values[n]),number_evaluated_samples=getattr(values[n],'number_evaluated_samples',None),failure=failed.get(n,'')) for n in variants}
            scores=np.full(shape,np.nan);flags=np.zeros(shape,bool);done=np.zeros(shape,bool);imported=np.zeros(shape,bool)
            save_state(store,job,observed,scores,flags,done,imported)
        for j,r in enumerate(local):
            item=observed[r['variant']];value=item['value'];count=item['number_evaluated_samples'];expected=r['reference_number_evaluated_samples']
            ok=value is not None and abs(value-r['reference_statistic'])<=1e-8 and count is not None and expected is not None and abs(count-expected)<1e-8
            r.update(observed=value,number_evaluated_samples=count,status='testing' if ok and not randomizer_error else 'not_tested_no_exchangeable_blocks' if ok else 'not_tested_baseline_mismatch',
                reason=randomizer_error if ok else f'Original score/count {r["reference_statistic"]}/{expected}; reconstructed {value}/{count}.',null=[],null_fit_failures=0)
        last_log=time.monotonic();timings=[]
        for pi in range(B):
            active=[j for j,r in enumerate(local) if r['status']=='testing' and mc_result(r['observed'],r['null'],B)['status']=='incomplete']
            if not active:break
            missing=[j for j in active if not done[pi,j]]
            if missing and old is not None:
                cached=old[0].load_draw(name,pi,len(old[1]))
                if cached is not None:
                    for j in missing:
                        k=v.key(mode,size,local[j]['variant']);oi=old[1].index(k);value=cached[0][oi]
                        if not np.isnan(value):
                            # A finite old preset result has identical outer fits. Old inner failures
                            # (+inf) remain conservative when that unused inner gate is removed.
                            scores[pi,j]=value;flags[pi,j]=cached[1][oi];done[pi,j]=True;imported[pi,j]=True
                missing=[j for j in active if not done[pi,j]]
            if missing:
                seed=SEED+int(digest(name)[:8],16)+pi
                tick=time.monotonic();y=batch.y if randomizer is None else randomizer.draw(seed)
                values,failed=evaluate(batch,y,mode,size,[variants[j] for j in missing],modules,seed)
                timings.append(time.monotonic()-tick)
                for j in missing:
                    n=variants[j];scores[pi,j]=values.get(n,np.inf);flags[pi,j]=n in failed or np.isinf(scores[pi,j]);done[pi,j]=True
            # Include exactly the prefix visited. Never let future draws affect early-stop decisions.
            for j in active:
                if done[pi,j]:local[j]['null'].append(float(scores[pi,j]));local[j]['null_fit_failures']+=int(flags[pi,j])
            if missing or any(imported[pi,j] for j in active):save_state(store,job,observed,scores,flags,done,imported)
            if pi==0 or (pi+1)%5==0 or time.monotonic()-last_log>=30:
                estimate=f'; this condition at most ~{np.median(timings[-10:])*(B-pi-1)/60:.1f} min more if all draws needed' if timings else ''
                print(f'SAVED condition {ji}/{len(jobs)}, null {pi+1}/{B}; {len(active)} active{estimate}',flush=True);last_log=time.monotonic()
                save_table(store,rows)
            if time.monotonic()-started>args.max_hours*3600:
                save_table(store,rows);print('Session checkpointed. Rerun the SAME part to resume; other parts are independent.',flush=True);return
        for j,r in enumerate(local):r['imported_null_draws']=int(imported[:,j].sum())
        save_table(store,rows)
        print(f'FINISHED condition {ji}/{len(jobs)}; part elapsed {(time.monotonic()-started)/60:.1f} min',flush=True)
    if any(r['status']=='pending' for r in rows):raise ValueError('Unvisited planned test')
    save_table(store,rows)
    store.json('complete.json',dict(status='completed',part=args.part,protocol_sha256=digest(protocol),
        checksums={n:sha256((store.root/n).read_bytes()).hexdigest() for n in ['results.csv','protocol.json','plan.json']}))
    print('PART COMPLETE:',args.part,'No global significance markers until all three parts are merged.',flush=True)


def verify_complete(root):
    marker=v.read(root/'complete.json')
    if marker.get('status')!='completed':raise ValueError('Invalid completion marker')
    for name,expected in marker['checksums'].items():v.checked(root/name,expected)
    return marker


def merge(output):
    output=Path(output);parts=[output/f'part{i}' for i in [1,2,3]]
    absent=[i+1 for i,p in enumerate(parts) if not (p/'complete.json').exists()]
    if absent:
        print('Waiting for completed parts:',absent,'Rerun ONLY this merge cell when all parts finish.',flush=True);return False
    for p in parts:verify_complete(p)
    protocols=[v.read(p/'protocol.json') for p in parts];plans=[v.read(p/'plan.json') for p in parts]
    if any(x!=protocols[0] for x in protocols) or any(x!=plans[0] for x in plans):raise ValueError('Part protocols/plans differ')
    plan=plans[0];by_id={};sources={}
    for i,p in enumerate(parts,1):
        for path in (p/'sources').glob('*.json'):
            value=v.read(path);prior=sources.setdefault(path.name,value)
            if prior!=value:raise ValueError('Source features differ across workers: '+path.name)
        for r in pd.read_csv(p/'results.csv',keep_default_na=False).to_dict('records'):
            if r['test_id'] in by_id or int(r['worker'])!=i:raise ValueError('Duplicate or wrongly assigned test')
            by_id[r['test_id']]=r
    expected={r['test_id'] for r in plan if r['worker']}
    if set(by_id)!=expected:raise ValueError('Missing/extra assigned tests')
    rows=[]
    for r in plan:
        if r['worker']:
            item=by_id[r['test_id']]
            for field in ['batch','target','mode','size','variant','scope','test_family']:
                if str(item[field])!=str(r[field]):raise ValueError('Result differs from frozen plan: '+field)
            if item['status'] in ['pending','testing','incomplete']:raise ValueError('Unfinished test in completed part')
            rows.append(item)
        else:rows.append(dict(r,status='not_tested_'+r['scope'],reason=r['scope_reason'],p_mc=None,p_for_correction=1.))
    frame=pd.DataFrame(rows);frame['p_for_correction']=pd.to_numeric(frame.p_for_correction,errors='raise');frame['q_bh']=1.;frame['p_holm']=1.
    for _,g in frame.groupby('test_family'):
        frame.loc[g.index,'q_bh']=adjust(g.p_for_correction.to_numpy(),'bh');frame.loc[g.index,'p_holm']=adjust(g.p_for_correction.to_numpy(),'holm')
    p=pd.to_numeric(frame.p_mc,errors='coerce');complete=frame.status.eq('complete')
    frame['marker']=np.where(complete&p.lt(.05),'raw p<.05 (exploratory)',np.where(complete|frame.status.eq('early_stop_not_significant'),'not significant','not tested'))
    frame['report_final']=True
    store=Checkpoints(output/'merged',5_000_000);store.json('protocol.json',protocols[0]);store.write('significance_results.csv',frame.to_csv(index=False).encode(),replace=True)
    store.json('complete.json',dict(status='completed',rows=len(frame),checksums={n:sha256((store.root/n).read_bytes()).hexdigest() for n in ['protocol.json','significance_results.csv']}),replace=True)
    print('MERGED:',len(frame),'original hypotheses. Scores unchanged. Results:',store.root,flush=True);return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--thesis-root',type=Path);p.add_argument('--historical-root',type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--old-output',type=Path);p.add_argument('--part',type=int,choices=[1,2,3]);p.add_argument('--merge',action='store_true')
    p.add_argument('--free-drive-bytes',type=int);p.add_argument('--max-hours',type=float,default=5)
    args=p.parse_args()
    if args.merge:merge(args.output);return
    if not args.part or not args.thesis_root or not args.historical_root or args.free_drive_bytes is None:p.error('Worker requires part, thesis-root, historical-root, free-drive-bytes')
    if args.old_output is None:args.old_output=args.thesis_root/'Results/word_sentiment_eeg/v9_significance'
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):run(args)


if __name__=='__main__':main()
