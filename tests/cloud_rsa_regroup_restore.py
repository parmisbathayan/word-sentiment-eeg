"""Restoration reproduces learned features; no training is called during retest."""
from pathlib import Path
import sys,tempfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import cross_dataset_rsa as old
import cross_dataset_rsa_core as c
import cross_dataset_rsa_regroup_test as r
from word_sentiment_eeg.paper_small_checkpoints import ImmutableStore
from word_sentiment_eeg.common import file_digest
rng=np.random.default_rng(31)
m=pd.DataFrame([dict(dataset=d,subject=str(s),reader=f'{d}/{s}',event_id=f'{d}/{s}/{j}')
    for d in ['teco','zuco'] for s in range(9) for j in range(10)])
X=rng.normal(size=(len(m),48)).astype(np.float32);pre=rng.normal(size=(len(m),12)).astype(np.float32)
folds=c.reader_folds(m);tr=np.flatnonzero(folds!=0);fit,val=c.validation_readers(m,tr)
with tempfile.TemporaryDirectory() as tmp:
    store=ImmutableStore(Path(tmp),2_000_000);inp='full_0_800';mode='reader_fold1'
    z,pca,model,emb,diagnostic=old.fit_representations(m,X,fit,val,Path('models')/mode/inp,
        store,'cpu',1,c.stable_seed(c.SEED,mode,inp),np.flatnonzero(folds==0))
    manifest={'checksums':{f'models/{mode}/{inp}/model.pt':file_digest(Path(tmp)/f'models/{mode}/{inp}/model.pt')}}
    original=c.train_vae
    def forbidden(*a,**k):raise AssertionError('Retraining was attempted')
    c.train_vae=forbidden
    try:z2,p2,m2,e2,pr=r.restore(m,X,pre,fit,val,mode,inp,Path(tmp),manifest,'cpu')
    finally:c.train_vae=original
    np.testing.assert_array_equal(z,z2);np.testing.assert_array_equal(emb,e2)
    np.testing.assert_array_equal(pca.transform(z),p2.transform(z2))
    ds=m.dataset.to_numpy();ix=c.balanced_sample(m,tr,12000,c.SEED)
    expected=c.SharedTransform().fit(pre[ix],ds[ix]).transform(pre,ds)
    np.testing.assert_array_equal(pr,expected)
print('PASS: original transforms, saved weights, PCA/embedding reproduction, pre-onset training roster ordering, no training during restore.')
