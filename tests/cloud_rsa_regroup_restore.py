"""Restoration reproduces learned features; no training is called during retest."""
from pathlib import Path
import sys,tempfile,gzip,json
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
    ds=m.dataset.to_numpy();ix=c.balanced_sample(m,fit,12000,c.SEED)
    expected=c.SharedTransform().fit(pre[ix],ds[ix]).transform(pre,ds)
    np.testing.assert_array_equal(pr,expected)
print('PASS: original transforms, saved weights, PCA/embedding reproduction, fitting-only pre-onset roster, no training during restore.')

# Use the original driver as the independent reference, so a copied incorrect
# expectation cannot bless a different preprocessing population again.
rows=[];post=[];baseline=[];truth=[]
for dataset in ['teco','zuco']:
    for subject in range(9):
        for label in range(2):
            for j in range(45):
                rows.append(dict(dataset=dataset,task='task1' if dataset=='teco' else 'SR',subject=str(subject),
                    reader=f'{dataset}/{subject}',event_id=f'{dataset}/{subject}/{label}/{j}',
                    source_key=f'{dataset}/{label}/{j}',word_length=3+label,relative_word_position=j/45,
                    sentence_length=20,is_control=False))
                post.append(rng.normal(size=48)+label*.1)
                baseline.append(rng.normal(size=12)+(subject+1)*np.linspace(-.1,.3,12))
                truth.append(label)
m=pd.DataFrame(rows);X=np.asarray(post,np.float32);pre=np.asarray(baseline,np.float32);y=np.asarray(truth)
from word_sentiment_eeg.common import digest
with tempfile.TemporaryDirectory() as tmp:
    source=Path(tmp)/'original';original_store=ImmutableStore(source,20_000_000)
    results,_=old.run(m,X,pre,{'sentiment_binary':(y,['negative','positive'])},original_store,
        device='cpu',epochs=1,permutations=7,regroupings=3,inputs=['full_0_800'])
    proof={'synthetic':'original-driver-reference'};label_proof={'fixed':'synthetic'}
    original_store.json('source_identity.json',proof)
    original_store.json('targets/sentiment_binary/definition.json',{'classes':['negative','positive'],'proof':label_proof})
    manifest={'checksums':{str(p.relative_to(source)):file_digest(p) for p in source.rglob('*') if p.is_file()}}
    changed={name:getattr(old,name) for name in ['load_cached','target_labels','TARGETS','INPUTS']}
    original_train=c.train_vae
    old.load_cached=lambda thesis:(m,X,pre,proof)
    old.target_labels=lambda thesis,meta,target:(y,['negative','positive'],label_proof)
    old.TARGETS=['sentiment_binary'];old.INPUTS=['full_0_800'];c.train_vae=forbidden
    output=ImmutableStore(Path(tmp)/'retest',10_000_000)
    try:r.prepare(Path(tmp),source,manifest,output,'cpu')
    finally:
        c.train_vae=original_train
        for name,value in changed.items():setattr(old,name,value)
    saved=list((output.root/'edges').glob('*/*/*.json.gz'))
    assert len(saved)==3
    for path in saved:
        panel=json.loads(gzip.decompress(path.read_bytes()))
        assert len(panel['panels'])==45
        assert all(p['stats']['rsa_rho']==p['observed'] for p in panel['panels'])
print('PASS: original-driver end-to-end reproduction, all 3 folds × 3 regroupings × 5 representations × 3 dataset panels, no retest training.')
