"""Cloud-only adapter comparisons against pinned original experiment drivers."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,os,sys,tempfile
import ast
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import v9_significance as v
modules=v.historical(Path(os.environ['HISTORICAL_ROOT']))
t,l,c,f,initial,s,sw=modules
from sklearn.metrics import balanced_accuracy_score,mean_absolute_error
from threadpoolctl import threadpool_limits


def fixture():
    rng=np.random.default_rng(81)
    m=pd.DataFrame([dict(event_id=f'{r}-{j}',dataset='teco',task='task1',subject=f'R{r}',
        sentence_key=f'S{j//4}',word_index=j%4,word_identity=f'W{j%16}',sentence_position=j//4,
        onset_sample_sentence_0based=j%4*2400,word_length=j%7+2,relative_word_position=(j%4)/3,
        sentence_length=4,is_control=False,first_fixation_duration_ms=100+(j%3)*100,
        native_hz=1200,first_onset=j%4*2400,later_onset=j%4*2400+180)
        for r in range(12) for j in range(96)])
    y=np.array([(int(row.event_id.split('-')[1])//4+row.word_index)%2 for row in m.itertuples()])
    m['truth']=np.where(y,'positive','negative')
    post=rng.normal(size=(len(m),48)).astype('float32');post[:,0]+=.3*y
    pre=rng.normal(size=(len(m),12)).astype('float32')
    features=t.regional_inputs(post,pre);features={k:features[k] for k in ['regional_bins','region_anterior','pre_control']}
    features['metadata_control']=c.metadata_four(m).astype('float32')
    return m,y,features,rng


def batch(kind,m,y,x,variants,mode='sentence',size=1):
    return v.Batch('fixture',kind,'sentiment_binary',m,y,x,['negative','positive'],{},[(mode,str(size),variants)],{})


def close(expected,actual):
    for key,value in expected.items():
        assert abs(value-actual[key])<1e-12,(key,value,actual)


def adapters():
    m,y,x,rng=fixture();variants=['fixed_eeg','selected_eeg','pre_control']
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        for kind,score,splitter in [('standard',t.score,t.split),('linguistic',l.limited_score,l.safe_splits)]:
            store=t.ImmutableStore(path/kind,50_000_000)
            with patch.object(t,'MODELS',['lr_1','lda']):
                rows,_,_=t.evaluate(m,y,x,['negative','positive'],dict(modes=['sentence'],sizes=[1,10,'max40']),store,'fixture',
                    models=['lr_1','lda'],splitter=splitter,scorer=score)
                frame=t.summarize(rows)
                b=batch(kind,m,y,x,variants)
                for size in [1,10,'max40']:
                    actual=v.standard_condition(b,y,'sentence',str(size),variants,modules)
                    expected={r.variant:r.balanced_accuracy for r in frame[frame['size'].eq(str(size))&frame.variant.isin(variants)].itertuples()}
                    assert len(expected)==3
                    close(expected,actual)
                    for val in actual.values():assert val.number_evaluated_samples==int(frame[(frame['size']==str(size))&frame.variant.eq('fixed_eeg')].test_examples.iloc[0])
                # Null labels must rerun inner input/model selection, not freeze winners.
                shuffled=v.BlockLabels(m,y,'sentiment_binary').draw(42)
                original=t.estimator
                with patch.object(t,'estimator',wraps=original) as fits:
                    v.standard_condition(b,shuffled,'sentence','1',variants,modules)
                assert fits.call_count>20,'Selected model was not refitted/reselected under the null'
        base={'post':x['regional_bins'],'pre':x['pre_control'],'nuisance':rng.normal(size=(len(m),6))}
        frame,_=initial.analyze(m,base,t.ImmutableStore(path/'initial',50_000_000));frame=pd.DataFrame(frame)
        b=batch('initial',m,y,base,['fixed_eeg','pre_control'])
        for mode in ['sentence','word','reader']:
            for size in ['1','max40']:
                which=['fixed_eeg'] if size=='1' else ['fixed_eeg','pre_control']
                actual=v.initial_condition(b,y,mode,size,which,modules)
                for variant in which:
                    expected=frame[frame['split'].eq(mode)&frame.maximum_trials.eq(1 if size=='1' else 40)&frame.feature.eq('post' if variant=='fixed_eeg' else 'pre')&frame.model.eq('logistic')].iloc[0]
                    assert abs(actual[variant]-expected.balanced_accuracy)<1e-12
                    assert actual[variant].number_evaluated_samples==expected.test_examples
        montage=pd.DataFrame(dict(channel=[f'C{i}' for i in range(12)],region=np.repeat(t.a.REGIONS,2)))
        spatial=s.spatial_features(rng.normal(size=(len(m),12)),rng.normal(size=(len(m),12)),base,montage)
        spatial={k:value for k,value in spatial.items() if k not in ['word_eye_control','dummy']}
        with patch.dict(s.SPEC,regroupings40=2):
            frame=pd.DataFrame(s.evaluate(m,spatial,t.ImmutableStore(path/'spatial',50_000_000)))
            b=batch('spatial',m,y,spatial,[*spatial,'selected_region'])
            for size in [1,40]:
                actual=v.spatial_condition(b,y,'reader',str(size),[*spatial,'selected_region'],modules)
                expected=frame[frame['size'].eq(size)].groupby('variant').balanced_accuracy.mean().to_dict();close(expected,actual)
        sweep={'channels_224_304':rng.normal(size=(len(m),12)), 'regional_bins':x['regional_bins'],
               'pre_control':x['pre_control'],'nuisance':base['nuisance']}
        with patch.object(sw,'MODELS',['lr_1','lda']):
            rows,_=sw.evaluate(m,sweep,t.ImmutableStore(path/'sweep',50_000_000),modes=['sentence'],sizes=[1,10],models=['lr_1','lda'])
            for size in [1,10]:
                b=batch('sweep',m,y,sweep,['fixed_reference','selected_eeg','pre_control'])
                actual=v.sweep_condition(b,y,'sentence',str(size),b.conditions[0][2],modules)
                for variant,value in actual.items():
                    cases=[r for r in rows if r['size']==size and r['variant']==variant]
                    assert len(cases)==3 and abs(value-sw.summarize(cases))<1e-12
        cm,cy,cx,_=c.collapse(m,y,['negative','positive'])
        rows,_=c.run_standalone(m,y,['negative','positive'],'fixture',t.ImmutableStore(path/'control',50_000_000),sizes=[1,10,'max40'])
        for row in rows:
            if row['model']!='metadata_four':continue
            b=batch('control',cm,cy,{'metadata_four':cx},['metadata_four'])
            actual=v.control_condition(b,cy,row['mode'],row['size'],['metadata_four'],modules)['metadata_four']
            assert abs(actual-row['balanced_accuracy'])<1e-12 and actual.number_evaluated_samples==row['test_examples']
        pairx=rng.normal(size=(len(m),2,48)).astype('float32');pairpre=rng.normal(size=(len(m),2,12)).astype('float32')
        rows,_=f.analyze_pairs(m,pairx,pairpre,t.ImmutableStore(path/'pair',50_000_000))
        pairfeatures=dict(post=pairx,pre=pairpre,metadata_four=np.repeat(c.metadata_four(m)[:,None,:],2,axis=1))
        for mode in ['sentence','reader','word']:
            for size in ['1','10','40','max40']:
                expected={r['model']:r['balanced_accuracy'] for r in rows if r['mode']==mode and str(r['size'])==size and r['model']!='dummy'}
                if not expected:continue
                b=batch('paired',m,y,pairfeatures,list(expected))
                actual=v.paired_condition(b,y,mode,size,b.conditions[0][2],modules)
                close(expected,actual)
        b=batch('numeric',m,m.word_length.to_numpy(float),x,['ridge1','ridge100','extra_trees','pre_ridge1'])
        for mode in ['sentence','word','reader']:
            actual=v.numeric_condition(b,b.y,mode,'1',b.conditions[0][2],modules)
            folds=c.numeric_folds(m,b.y,mode);d=[c.regression_score(x['regional_bins'],b.y,tr,te,'dummy') for tr,te,_ in folds]
            yy=np.concatenate([r['truth'] for r in d]);dummy=mean_absolute_error(yy,np.concatenate([r['prediction'] for r in d]))
            for name,value in actual.items():
                cases=[c.regression_score(x['pre_control' if name=='pre_ridge1' else 'regional_bins'],b.y,tr,te,'ridge1' if name=='pre_ridge1' else name) for tr,te,_ in folds]
                assert abs(value-(dummy-mean_absolute_error(yy,np.concatenate([r['prediction'] for r in cases]))))<1e-12
                assert value.number_evaluated_samples==len(yy)


def checkpoint_driver():
    m,y,x,_=fixture();refs={v.key('sentence',1,vv):dict(observed=value,test_examples=len(m)) for vv,value in [('fixed_eeg',.9),('pre_control',.5)]}
    b=v.Batch('fixture','standard','sentiment_binary',m,y,x,['negative','positive'],refs,v.conditions(refs),{})
    planned=[dict(test_id=b.name+'__'+k,batch=b.name,target=b.target,mode='sentence',size='1',variant=k.split('__')[-1],
        reference_statistic=r['observed'],reference_number_evaluated_samples=len(m),test_family=v.family_kind(b.kind,k.split('__')[-1]),
        observed=None,status='pending',null=[],null_fit_failures=0) for k,r in refs.items()]
    class Pool:
        def __init__(self,*args):self.root=Path('/fixture')
        def batches(self):yield b
    calls=[]
    def evaluate(bb,yy,mm,active=None,seed=None):
        calls.append(seed);true=seed is None
        return {k:v.Statistic(r['observed'] if true else (.8 if 'pre_control' in k else .1),len(m))
                for k,r in refs.items() if active is None or k in active},{}
    with tempfile.TemporaryDirectory() as tmp:
        args=SimpleNamespace(historical_root=Path('/fixture'),thesis_root=Path('/fixture'),output=Path(tmp),budget_bytes=50_000_000,
            free_drive_bytes=50_000_000,permutations=99,seed=4,minimum_blocks=10,max_hours=0)
        with patch.object(v,'historical',return_value=modules),patch.object(v,'Pools',Pool),patch.object(v,'inventory',side_effect=lambda *a:[dict(r,null=[]) for r in planned]),patch.object(v,'evaluate_batch',side_effect=evaluate):
            v.run(args)
            assert not (Path(tmp)/'complete.json').exists()
            assert pd.read_csv(Path(tmp)/'significance_results.csv').marker.eq('provisional — run unfinished').all()
            first_null=calls[-1];args.max_hours=1;calls.clear();v.run(args)
            assert first_null not in calls,'Saved null draw was refitted'
            assert None not in calls,'Observed baseline was unnecessarily refitted'
            frame=pd.read_csv(Path(tmp)/'significance_results.csv');assert frame.report_final.all()
            assert len(frame)==2 and frame.set_index('variant').loc['fixed_eeg','p_mc']==.01
            assert frame.set_index('variant').loc['pre_control','status']=='early_stop_not_significant'
            assert frame.set_index('variant').loc['pre_control','null_fit_failures']==0
            before=len(calls);v.run(args);assert len(calls)==before,'Finished tests refitted on rerun'
    # Correction includes unvisited planned tests; never label a partial report final.
    with tempfile.TemporaryDirectory() as tmp:
        store=v.Checkpoints(tmp)
        rows=[dict(test_family='eeg_classification',status='testing',observed=.9,null=[.1]*99),
              dict(test_family='eeg_classification',status='pending',observed=None,null=[])]
        report=v.report(store,rows,99)
        assert report.q_bh.iloc[0]==.02 and not report.report_final.any()


def inventory_and_notebook():
    # Inventory all families before any fit; do not count obsolete/dummy controls.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def saved(folder,name,frame):
            p=root/folder;p.mkdir(exist_ok=True);frame.to_csv(p/name,index=False)
            state=json.loads((p/'complete.json').read_text()) if (p/'complete.json').exists() else dict(status='completed',checksums={})
            state['checksums'][name]=v.sha256((p/name).read_bytes()).hexdigest();(p/'complete.json').write_text(json.dumps(state))
        standard=pd.DataFrame([dict(target=target,mode='sentence',size=1,variant='fixed_eeg',balanced_accuracy=.6,test_examples=30,completed_folds=3)
            for target in list(t.PLAN)+['pos','content_function','word_identity5','word_identity10','semantic_nouns','zuco_reading_task']])
        for name in ['teco_other_targets','teco_sentiment_unseen_readers','linguistic_targets']:saved(name,'summary.csv',standard)
        saved('teco_average40','scores.csv',pd.DataFrame([dict(split='reader',maximum_trials=40,feature='post',model='logistic',balanced_accuracy=.6,test_examples=30)]))
        saved('teco_spatial40','scores.csv',pd.DataFrame([dict(size=40,variant=variant,balanced_accuracy=.6,test_examples=30) for variant in ['whole_head','word_eye_control','dummy']]))
        saved('teco_classification_sweep','summary.csv',pd.DataFrame([dict(mode='reader',size=1,variant='selected_eeg',balanced_accuracy=.6,test_examples=30)]))
        saved('experiment_review_followup','confirmed_fixation_results.csv',pd.DataFrame([dict(mode='reader',size=1,model='fixed_eeg',balanced_accuracy=.6,test_examples=30)]))
        saved('experiment_review_followup','corrected_occurrence_controls.csv',pd.DataFrame([dict(target=target,mode='word',size=1,model=model,balanced_accuracy=.6,test_examples=30) for target in ['pos','repetition'] for model in ['metadata_four','dummy']]))
        saved('experiment_review_followup','eeg_numeric_predictions.csv',pd.DataFrame([dict(target='word_length',mode='reader',model=model,mean_absolute_error=mae,test_events=30) for model,mae in [('dummy',2.),('ridge1',1.5)]]))
        rows=v.inventory(root,modules)
        assert len({r['test_id'] for r in rows})==len(rows)
        assert len([r for r in rows if r['batch'].startswith('control__')])==1
        assert not any(r['variant'] in ['dummy','word_eye_control'] or r['target']=='repetition' for r in rows)
        assert [r for r in rows if r['batch']=='numeric__word_length'][0]['reference_statistic']==.5
        corrupted=root/'teco_average40/scores.csv';corrupted.write_bytes(b'corrupt')
        try:v.inventory(root,modules)
        except ValueError as error:assert 'checksum' in str(error)
        else:raise AssertionError('Corrupt historical summary accepted')
    path=ROOT/'notebooks/v9_significance.ipynb'
    if path.exists():
        book=json.loads(path.read_text());assert len({c['id'] for c in book['cells']})==len(book['cells'])
        for cell in book['cells']:
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
        source='\n'.join(''.join(c['source']) for c in book['cells'])
        assert 'MPLBACKEND' in source and '--permutations' in source and 'storageQuota' in source


if __name__=='__main__':
    with threadpool_limits(limits=1),redirect_stdout(StringIO()):adapters();checkpoint_driver();inventory_and_notebook()
    print('All seven historical adapters, nested null selection, exact score/count reproduction, immutable resume, early stopping and complete-family reporting passed.')
