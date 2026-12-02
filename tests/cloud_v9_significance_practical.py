"""Cloud-only equivalence, resume/merge tests and a representative-shape CPU timing."""
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import json, os, sys, tempfile, time
from types import SimpleNamespace
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v9_significance_practical as p
import cloud_v9_significance as original
v=p.v;modules=original.modules;t,l,c,f,initial,s,sw=modules
from threadpoolctl import threadpool_limits


def equivalence():
    m,y,x,rng=original.fixture()
    for kind in ['standard','linguistic']:
        b=original.batch(kind,m,y,x,['fixed_eeg','pre_control'])
        shuffled=v.BlockLabels(m,y,'sentiment_binary').draw(42)
        for truth in [y,shuffled]:
            for mode in ['sentence','reader','familiar']:
                for size in ['1','10','max40']:
                    try:old=v.standard_condition(b,truth,mode,size,['fixed_eeg','pre_control'],modules)
                    except ValueError:continue # Old inner gate can fail; +inf import remains conservative.
                    with patch.object(t,'estimator',wraps=t.estimator) as fits:
                        new=p.fast_standard(b,truth,mode,size,['fixed_eeg','pre_control'],modules)
                    assert fits.call_count<=6,'Preset path still runs selection'
                    original.close(old,new)
                    for name in old:assert old[name].number_evaluated_samples==new[name].number_evaluated_samples
        with patch.object(t,'MODELS',['lr_1','lda']),patch.object(t,'estimator',wraps=t.estimator) as fits:
            p.evaluate(b,y,'sentence','10',['selected_eeg'],modules)
        assert fits.call_count>20,'Selected null search omitted'
    sx={'channels_224_304':rng.normal(size=(len(m),12)).astype('float32'),'regional_bins':x['regional_bins'],
        'pre_control':x['pre_control'],'nuisance':rng.normal(size=(len(m),6))}
    b=original.batch('sweep',m,y,sx,['fixed_reference','pre_control'])
    for truth in [y,shuffled]:
        for mode in ['sentence','reader','mixed']:
            for size in ['1','10']:
                try:old=v.sweep_condition(b,truth,mode,size,b.conditions[0][2],modules)
                except ValueError:continue
                new=p.fast_sweep(b,truth,mode,size,b.conditions[0][2],modules);original.close(old,new)
                for name in old:assert old[name].number_evaluated_samples==new[name].number_evaluated_samples


def record(batch,mode,size,variant,score=.6):
    return dict(test_id=f'{batch}__{mode}__{size}__{variant}',batch=batch,target=batch.split('__')[-1],mode=mode,size=size,
        variant=variant,reference_statistic=score,reference_number_evaluated_samples=30,test_family='eeg_classification')


def scope_merge():
    rows=[]
    for target in ['reader_identity','fixation_200','fixation_150','sentiment_binary']:
        for mode in ['sentence','reader','familiar']:
            for size in ['1','10','40','max40']:
                for variant in ['fixed_eeg','selected_eeg','pre_control']:rows.append(record('teco_other_targets__'+target,mode,size,variant))
    rows+= [record('linguistic_targets__pos','reader',size,'selected_eeg') for size in ['10','40','max40']]
    rows[-2]['reference_statistic']=None
    plan=p.choose_plan(rows);assert plan==p.choose_plan(rows)
    chosen=[r for r in plan if r['scope']=='nested_selection']
    assert {(r['target'],r['mode'],r['size']) for r in chosen}=={('reader_identity','sentence','40'),('fixation_200','reader','40'),('pos','reader','max40')}
    assert {r['worker'] for r in plan if r['worker']}=={1,2,3}
    # Same condition cannot be assigned to two accounts.
    jobs={}
    for r in plan:
        if r['worker']:
            k=(r['batch'],r['mode'],r['size']);assert jobs.setdefault(k,r['worker'])==r['worker']
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);proto={'plan':v.digest(plan)}
        assert p.merge(root) is False
        for i in [1,2,3]:
            store=v.Checkpoints(root/f'part{i}');store.json('protocol.json',proto);store.json('plan.json',plan)
            local=[dict(r,observed=.6,status='testing',null=[0.]*199,null_fit_failures=0) for r in plan if r['worker']==i]
            p.save_table(store,local)
            store.json('complete.json',dict(status='completed',checksums={n:p.sha256((store.root/n).read_bytes()).hexdigest() for n in ['protocol.json','plan.json','results.csv']}))
        assert p.merge(root)
        frame=pd.read_csv(root/'merged/significance_results.csv');assert len(frame)==len(plan)
        assert (frame.loc[frame.status.eq('complete'),'p_mc']==.005).all()
        assert frame.loc[frame.status.str.startswith('not_tested'),'p_for_correction'].eq(1).all()
        (root/'part2/results.csv').write_text('corrupt')
        try:p.merge(root)
        except ValueError:pass
        else:raise AssertionError('Corrupt part accepted')
    # MC interval must flag threshold uncertainty; do not average p-values.
    r=dict(rows[0],observed=.6,status='testing',null=[.7]*9+[.5]*190)
    result=p.summarize([r])[0];assert result['p_mc']==.05 and result['mc_threshold_uncertain']
    # Interrupted state preserves exact visited slots, floats and failures.
    with tempfile.TemporaryDirectory() as tmp:
        store=v.Checkpoints(tmp);scores=np.array([[.1,np.inf],[np.nan,np.nan]]);flags=np.isinf(scores);done=~np.isnan(scores)
        p.save_state(store,'job',{'x':1},scores,flags,done,np.zeros_like(done))
        observed,restored,ff,dd,ii=p.load_state(store.root/'states/job.npz',scores.shape)
        assert observed=={'x':1};np.testing.assert_equal(restored,scores);np.testing.assert_equal(dd,done)


def worker_resume():
    m,y,x,_=original.fixture();rows=[]
    for size in ['1','10','max40']:
        rows.append(record('fixture','sentence',size,'fixed_eeg'))
    batch=original.batch('standard',m,y,x,['fixed_eeg']);batch.name='fixture'
    calls=[]
    def evaluate(b,truth,mode,size,names,mods,seed=None):
        calls.append((size,seed))
        return {name:v.Statistic(.6 if seed is None else .4,30) for name in names},{}
    class Pools:
        def __init__(self,*args):self.root=Path('/unused')
    with tempfile.TemporaryDirectory() as tmp,patch.object(p,'B',19),patch.object(v,'historical',return_value=modules),patch.object(v,'Pools',Pools),patch.object(v,'inventory',return_value=rows),patch.object(p,'load_batch',return_value=batch),patch.object(p,'evaluate',side_effect=evaluate):
        root=Path(tmp)
        for part in [1,2,3]:
            args=SimpleNamespace(thesis_root=root,historical_root=root,output=root/'output',old_output=root/'old',part=part,free_drive_bytes=100_000_000,max_hours=-1.)
            p.run(args) # Stop after first null draw, retaining observed fit.
            before=len(calls);args.max_hours=1.;p.run(args)
            assert len(calls)-before==18,'Observed fit or completed draw repeated on resume'
            before=len(calls);p.run(args);assert len(calls)==before,'Completed worker refitted'
        assert p.merge(root/'output')
        frame=pd.read_csv(root/'output/merged/significance_results.csv');assert len(frame)==3 and frame.status.eq('complete').all()


def benchmark():
    # Public synthetic data, no private features/texts. 12 readers, 21,216 rows, 48 columns.
    rng=np.random.default_rng(918);n=21216;j=np.tile(np.arange(n//12),12);readers=np.repeat(np.arange(12),n//12)
    m=pd.DataFrame(dict(event_id=np.arange(n).astype(str),dataset='teco',task='task1',subject=readers.astype(str),
        sentence_key=(j//8).astype(str),word_identity=('w'+pd.Series(j%120).astype(str)).to_numpy(),word_index=j%8,
        sentence_position=j//8,onset_sample_sentence_0based=(j%8)*2400))
    post=rng.normal(size=(n,48)).astype('float32');pre=rng.normal(size=(n,12)).astype('float32')
    x=t.regional_inputs(post,pre);x={k:a for k,a in x.items() if k not in ['metadata_control']}
    times=[]
    for target,y,names in [('reader_identity',readers,[str(i) for i in range(12)]),('fixation_200',rng.integers(0,2,n),['short','long'])]:
        b=v.Batch('bench','standard',target,m,y,x,names,{},[],{})
        for size in ['1','40']:
            start=time.monotonic();result=p.fast_standard(b,y,'sentence',size,['fixed_eeg','pre_control'],modules);elapsed=time.monotonic()-start
            times.append(dict(target=target,size=size,seconds=round(elapsed,3),scores={k:float(a) for k,a in result.items()}))
        start=time.monotonic();result=v.standard_condition(b,y,'sentence','40',['selected_eeg'],modules)
        times.append(dict(target=target,size='40',nested_selected=True,seconds=round(time.monotonic()-start,3)))
    print('REPRESENTATIVE_SYNTHETIC_CPU_TIMINGS '+json.dumps(times),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        with redirect_stdout(StringIO()):equivalence();scope_merge();worker_resume()
        print('Fast preset observed/null scores and counts match; selected models reselected; deterministic three-way scope; verified global merge; exact resume and Monte Carlo uncertainty passed.',flush=True)
        benchmark()
