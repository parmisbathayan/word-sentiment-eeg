"""Small no-training tests; usable with the already bundled numpy/pandas runtime."""
from pathlib import Path
import sys,tempfile,unittest
from io import StringIO
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v9_significance_core import BlockLabels,ReaderLabels,TaskLabels,Checkpoints,adjust,mc_result,swap_pairs
import v9_significance as driver


class CoreTests(unittest.TestCase):
    def test_mixed_blank_numeric_reference_columns(self):
        frame=pd.read_csv(StringIO('mode,size,variant,completed_folds,balanced_accuracy,test_examples\nsentence,1,fixed_eeg,3,0.6,120\nsentence,40,fixed_eeg,2,,\n'),keep_default_na=False)
        refs=driver.reference_table(frame,['fixed_eeg'])
        self.assertEqual(refs['sentence__1__fixed_eeg']['observed'],.6)
        self.assertEqual(refs['sentence__1__fixed_eeg']['test_examples'],120.)
        self.assertIsNone(refs['sentence__40__fixed_eeg']['observed'])
        legacy=driver.legacy_reference(refs)
        self.assertIsNone(legacy['sentence__1__fixed_eeg']['observed'])
        self.assertEqual(legacy['sentence__1__fixed_eeg']['test_examples'],'120')
        raw=frame.to_dict('records')[0];self.assertEqual(refs['sentence__1__fixed_eeg']['reference'],raw)
        zero=frame.copy();zero.loc[0,'balanced_accuracy']='0'
        self.assertEqual(driver.reference_table(zero,['fixed_eeg'])['sentence__1__fixed_eeg']['observed'],0.)
        bad=frame.copy();bad.loc[0,'balanced_accuracy']='invalid'
        with self.assertRaises(ValueError):driver.reference_table(bad,['fixed_eeg'])
    def test_reference_repair_keeps_existing_statistics(self):
        old=dict(version='fixture',seed=4,code_sha256={'v9_significance.py':driver.REFERENCE_PARSER_SCRIPT_SHA256,'v9_significance_core.py':'same'})
        new=dict(old,code_sha256={'v9_significance.py':'parser-fix','v9_significance_core.py':'same'})
        before=[dict(test_id='a',batch='restored',reference_statistic=None,reference_number_evaluated_samples='120.0',status='pending')]
        after=[dict(before[0],reference_statistic=.6,reference_number_evaluated_samples=120.)]
        with tempfile.TemporaryDirectory() as root:
            store=Checkpoints(root);store.json('protocol.json',old);store.json('hypothesis_inventory.json',before)
            store.json('observed/restored.json',{'value':.6});store.save_draw('unaffected',0,[.4],[False])
            paths=['protocol.json','hypothesis_inventory.json','observed/restored.json','null/unaffected/00000.npz']
            snapshots={p:(store.root/p).read_bytes() for p in paths}
            self.assertEqual(driver.record_protocol(store,new),old)
            driver.record_inventory(store,after)
            for p,data in snapshots.items():self.assertEqual((store.root/p).read_bytes(),data)
            self.assertEqual(driver.read(store.root/'effective_hypothesis_inventory.json'),after)
            self.assertEqual(driver.record_protocol(store,new),old);driver.record_inventory(store,after)
            changed=[dict(after[0],reference_statistic=.7)]
            with self.assertRaises(ValueError):driver.record_inventory(store,changed)
    def fixture(self):
        meta=pd.DataFrame([dict(dataset='teco',task='task1',subject=f'R{r}',sentence_key=f'S{s}',word_index=j)
                           for s in range(20) for r in range(3) for j in range(2)])
        labels=np.array([(int(r.sentence_key[1:])+r.word_index)%2 for r in meta.itertuples()])
        return meta,labels
    def test_source_blocks(self):
        m,y=self.fixture();p=BlockLabels(m,y,'sentiment_binary');z=p.draw(4)
        assert not np.array_equal(y,z)
        np.testing.assert_array_equal(z,p.draw(4))
        for _,g in m.assign(label=z).groupby(['sentence_key','word_index']):self.assertEqual(g.label.nunique(),1)
        self.assertEqual(sorted(np.bincount(z)),sorted(np.bincount(y)))
        for _,g in m.assign(label=z).groupby('sentence_key'):self.assertEqual(set(g.label),{0,1})
    def test_reader_duration_and_scalar(self):
        m,y=self.fixture();duration=y.copy()
        for r in range(3):duration[m.subject.eq(f'R{r}')]=(duration[m.subject.eq(f'R{r}')]+r)%2
        z=BlockLabels(m,duration,'fixation_200').draw(9)
        for r in range(3):np.testing.assert_array_equal(np.bincount(z[m.subject.eq(f'R{r}')]),np.bincount(duration[m.subject.eq(f'R{r}')]))
        scalar=m.sentence_key.str[1:].astype(int).to_numpy(float)
        out=BlockLabels(m,scalar,'sentence_length').draw(8)
        self.assertFalse(np.array_equal(out,scalar))
        for _,g in m.assign(label=out).groupby('sentence_key'):self.assertEqual(g.label.nunique(),1)
        readers=m.subject.str[1:].astype(int).to_numpy();q=ReaderLabels(m,readers).draw(1)
        for _,g in m.assign(label=q).groupby(['sentence_key','subject']):self.assertEqual(g.label.nunique(),1)
    def test_no_row_shuffle_fallback(self):
        m,y=self.fixture()
        with self.assertRaisesRegex(ValueError,'exchangeable'):BlockLabels(m,np.zeros(len(y)), 'relative_word_position')
        y[0]=1-y[0]
        with self.assertRaisesRegex(ValueError,'invariant'):BlockLabels(m,y,'sentiment_binary')
    def test_whole_task_recordings(self):
        m=pd.DataFrame([dict(dataset='zuco',subject=f'R{r}',task=str(t)) for r in range(12) for t in range(3) for j in range(t+3)])
        y=m.task.to_numpy(int);z=TaskLabels(m,y).draw(4)
        self.assertFalse(np.array_equal(y,z))
        for _,g in m.assign(label=z).groupby(['subject','task']):self.assertEqual(g.label.nunique(),1)
        for _,g in m.assign(label=z).groupby('subject'):self.assertEqual(set(g.label),{0,1,2})
    def test_paired_swaps(self):
        m,_=self.fixture();a=np.repeat(np.array([[[1.,2.],[3.,4.]]]),len(m),axis=0)
        b=a*2;x,z=swap_pairs(m,a,b,11)
        for _,g in m.groupby('sentence_key'):
            np.testing.assert_array_equal(x[g.index],np.repeat(x[g.index[:1]],len(g),axis=0))
        np.testing.assert_array_equal(z,x*2)
        np.testing.assert_array_equal(np.sort(x,axis=1),a)
        np.testing.assert_array_equal(a[0],[[1,2],[3,4]])
    def test_mc_early_stop(self):
        r=mc_result(.7,[.6]*999,999);self.assertEqual(r['p_mc'],.001)
        r=mc_result(.7,[.8]*50,999);self.assertEqual(r['status'],'early_stop_not_significant');self.assertIsNone(r['p_mc'])
        self.assertEqual(r['p_for_correction'],1.)
        self.assertEqual(mc_result(.7,[.6]*50,999)['status'],'incomplete')
        self.assertEqual(mc_result(.7,[np.inf]*999,999)['p_mc'],1.)
        self.assertEqual(mc_result(.7,[.7]*999,999)['p_mc'],1.)
    def test_adjustment(self):
        np.testing.assert_allclose(adjust([.01,.04,.03]),[.03,.04,.04])
        np.testing.assert_allclose(adjust([.01,.04,.03],'holm'),[.03,.06,.06])
    def test_resume_corruption_and_budget(self):
        with tempfile.TemporaryDirectory() as root:
            store=Checkpoints(root,5000);store.save_draw('a',0,[.5,np.inf,np.nan],[False,True,False])
            before=store.used;store.save_draw('a',0,[.5,np.inf,np.nan],[False,True,False]);self.assertEqual(before,store.used)
            values,flags=Checkpoints(root,5000).load_draw('a',0,3);self.assertTrue(np.isinf(values[1]) and flags[1])
            self.assertIsNone(store.load_draw('a',1,3))
            with self.assertRaises(ValueError):store.load_draw('a',0,2)
            with self.assertRaises(ValueError):store.save_draw('a',0,[.6,np.inf,np.nan],[False,True,False])
            with self.assertRaises(OSError):store.write('too_big',b'a'*5001)


if __name__=='__main__':unittest.main()
