#!/usr/bin/env python3
"""Retest three saved regroupings jointly, restoring models without training."""
import argparse
from datetime import datetime, timezone
import gzip
import io
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import cross_dataset_rsa as old
import cross_dataset_rsa_core as c
from word_sentiment_eeg.common import digest, file_digest
from word_sentiment_eeg.paper_small_checkpoints import ImmutableStore

CAP=15_000_000
PERMUTATIONS=9999
KEYS=['input','target','representation','matrix']


def rank_edges(vectors, gm, left, right, metric):
    """Sufficient rank sums/counts per reader/class pair; no EEG is persisted."""
    ia=np.flatnonzero(gm.dataset.eq(left));ib=np.flatnonzero(gm.dataset.eq(right))
    S=c.similarity(vectors[ia],vectors[ib],metric)
    mask=np.isfinite(S)
    if left==right:
        mask &= np.triu(np.ones_like(mask),1).astype(bool)
        mask &= gm.reader.iloc[ia].to_numpy()[:,None]!=gm.reader.iloc[ib].to_numpy()[None,:]
    if mask.sum()<6:raise ValueError('Too few between-reader entries')
    ranks=rankdata((1-S)[mask]);centered=ranks-ranks.mean()
    nodes=sorted(set(zip(gm.reader.astype(str),gm.label.astype(int))))
    lookup={key:i for i,key in enumerate(nodes)}
    ids=np.array([lookup[key] for key in zip(gm.reader.astype(str),gm.label.astype(int))])
    li,ri=np.where(mask);codes=ids[ia[li]]*len(nodes)+ids[ib[ri]]
    counts=np.bincount(codes,minlength=len(nodes)**2)
    sums=np.bincount(codes,weights=centered,minlength=len(nodes)**2)
    selected=np.flatnonzero(counts)
    return dict(readers=[r for r,l in nodes],labels=[l for r,l in nodes],
        left=(selected//len(nodes)).tolist(),right=(selected%len(nodes)).tolist(),
        counts=counts[selected].tolist(),rank_sums=sums[selected].tolist(),
        norm=float(np.linalg.norm(centered)),entries=len(ranks))


def edge_null(edge,n,seed):
    labels=c.permutation_labels(tuple(edge['readers']),tuple(edge['labels']),n,seed)
    left=np.asarray(edge['left']);right=np.asarray(edge['right'])
    counts=np.asarray(edge['counts'],float);sums=np.asarray(edge['rank_sums'],float)
    result=[]
    for begin in range(0,n,256):
        lab=labels[begin:begin+256]
        different=(lab[:,left]!=lab[:,right]).astype(float)
        total=different@counts
        denominator=edge['norm']*np.sqrt(total-total*total/edge['entries'])
        if np.any(denominator<=1e-12):raise ValueError('Degenerate permuted class model')
        result.extend((different@sums/denominator).tolist())
    return np.asarray(result)


def restore(meta,post,pre,fit,val,mode,inp,source,manifest,device):
    """Same transforms and fitted weights as the completed run; never train."""
    ds=meta.dataset.astype(str).to_numpy();seed=c.stable_seed(c.SEED,mode,inp)
    balanced=c.balanced_sample(meta,fit,12000,seed)
    X=c.input_view(post,inp)
    transform=c.SharedTransform().fit(X[balanced],ds[balanced]);z=transform.transform(X,ds)
    pca=c.PCA(n_components=min(8,z.shape[1]-1),svd_solver='full').fit(z[balanced])
    relative=f'models/{mode}/{inp}/model.pt';path=source/relative
    if file_digest(path)!=manifest['checksums'][relative]:raise ValueError('Fitted model changed: '+relative)
    diagnostic=old.read(source/f'models/{mode}/{inp}/diagnostics.json')
    if diagnostic['training_event_digest']!=digest(meta.event_id.iloc[fit].tolist()):
        raise ValueError('Training event roster changed')
    vix=c.balanced_sample(meta,val,3000,seed+1)
    if diagnostic['validation_event_digest']!=digest(meta.event_id.iloc[vix].tolist()):
        raise ValueError('Validation event roster changed')
    saved=old.load_torch(path)
    model=c.make_vae(z.shape[1],min(8,z.shape[1]-1)).to(device)
    model.load_state_dict(saved['weights']);model.eval()
    embeddings=c.embeddings(model,z,device)
    # Match old.run exactly: validation readers never fit the pre-onset scaler.
    bix=c.balanced_sample(meta,fit,12000,c.SEED)
    pt=c.SharedTransform().fit(pre[bix],ds[bix]);pre_scaled=pt.transform(pre,ds)
    return z,pca,model,embeddings,pre_scaled


def verify(source,manifest,relative):
    path=source/relative
    if relative not in manifest['checksums'] or file_digest(path)!=manifest['checksums'][relative]:
        raise ValueError('Unverified completed source: '+relative)
    return path


def prepare(thesis,source,manifest,store,device):
    meta,post,pre,proof=old.load_cached(thesis)
    identity=old.read(verify(source,manifest,'source_identity.json'))
    if digest(proof)!=digest(identity):raise ValueError('Historical feature identity changed')
    folds=c.reader_folds(meta)
    history=pd.read_csv(verify(source,manifest,'results.csv'))
    targets={name:old.target_labels(thesis,meta,name) for name in old.TARGETS}
    for name,(y,classes,label_proof) in targets.items():
        definition=old.read(verify(source,manifest,f'targets/{name}/definition.json'))
        if digest(label_proof)!=digest(definition['proof']) or classes!=definition['classes']:
            raise ValueError('Historical target labels changed: '+name)
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    properties=old.four_properties(meta)
    for fold in range(3):
        mode=f'reader_fold{fold+1}';tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold)
        fit,val=c.validation_readers(meta,tr)
        pi=SimpleImputer(strategy='median',keep_empty_features=True).fit(properties[fit])
        ps=StandardScaler().fit(pi.transform(properties[fit]));props=ps.transform(pi.transform(properties))
        for inp in old.INPUTS:
            pending=[t for t in old.TARGETS if not (store.root/f'edges/{mode}/{inp}/{t}.json.gz').exists()]
            if not pending:continue
            print(f'RESTORE SAVED MODEL {mode}/{inp}; no training',flush=True)
            z,pca,model,emb,pre_scaled=restore(meta,post,pre,fit,val,mode,inp,source,manifest,device)
            for target in pending:
                y,classes,_=targets[target];panels=[]
                print(f'PREPARE RANK SUMS {mode}/{inp}/{target}: three saved groupings',flush=True)
                for repeat in range(3):
                    relative=f'groups/{mode}/{target}/grouping{repeat}.json.gz'
                    membership=json.loads(gzip.decompress(verify(source,manifest,relative).read_bytes()))
                    index=pd.Index(meta.event_id)
                    groups=[index.get_indexer(g) for g in membership['groups']]
                    if any(np.any(g<0) or len(g)!=40 for g in groups):raise ValueError('Missing exact40 group member')
                    gm=pd.DataFrame(membership['metadata'])
                    if any(not np.all(y[g]==row.label) or not np.all(folds[g]==fold) for g,row in zip(groups,gm.itertuples())):
                        raise ValueError('Group class/fold mismatch')
                    averaged=c.average(z,groups)
                    vectors={'features':averaged,'pca':pca.transform(averaged).astype(np.float32),
                        'vae_average_embeddings':c.average(emb,groups),'vae_encode_average':c.embeddings(model,averaged,device)}
                    if inp=='full_0_800':vectors['pre_onset']=c.average(pre_scaled,groups)
                    prop=c.average(props,groups)
                    for rep,v in vectors.items():
                        metric='pearson' if rep in ['features','pre_onset'] else 'cosine'
                        for left,right in old.PAIRS:
                            stats,_,_=c.rsa_case(v,gm,left,right,metric,0,c.stable_seed(c.SEED,target),prop)
                            prior=history[(history['mode']==mode)&(history['input']==inp)&(history.target==target)&
                                (history.representation==rep)&(history.matrix==left+'_'+right)&(history.regrouping==repeat)]
                            if len(prior)!=1 or abs(stats['rsa_rho']-float(prior.iloc[0].rsa_rho))>1e-4:
                                raise ValueError(f'Historical RSA reproduction failed: {mode}/{inp}/{target}/{repeat}/{rep}/{left}_{right}; '
                                    f"restored={stats['rsa_rho']:.9f}, saved={float(prior.iloc[0].rsa_rho) if len(prior)==1 else 'missing'}")
                            stats['rsa_rho']=float(prior.iloc[0].rsa_rho)
                            panels.append(dict(representation=rep,matrix=left+'_'+right,regrouping=repeat,
                                observed=stats['rsa_rho'],stats=stats,edge=rank_edges(v,gm,left,right,metric)))
                payload=dict(mode=mode,input=inp,target=target,panels=panels)
                payload['checksum']=digest(payload)
                store.bytes(f'edges/{mode}/{inp}/{target}.json.gz',gzip.compress(json.dumps(payload,sort_keys=True,allow_nan=False).encode(),mtime=0))
                print('SAVED compact rank checkpoint',mode,inp,target,flush=True)


def combine(source,store,n=PERMUTATIONS):
    buckets={};details=[]
    for path in sorted((store.root/'edges').glob('*/*/*.json.gz')):
        payload=json.loads(gzip.decompress(path.read_bytes()))
        if payload.pop('checksum')!=digest(payload):raise ValueError('Rank checkpoint checksum failed')
        for part in payload['panels']:
            key=(payload['input'],payload['target'],part['representation'],part['matrix'])
            buckets.setdefault(key,[]).append((payload['mode'],part))
    if len(buckets)!=255:raise ValueError(f'Expected 255 complete comparisons, found {len(buckets)}')
    history=pd.read_csv(source/'heldout_summary.csv');rows=[]
    for number,(key,parts) in enumerate(sorted(buckets.items()),1):
        if {(mode,p['regrouping']) for mode,p in parts}!={(f'reader_fold{f}',r) for f in [1,2,3] for r in range(3)} or len(parts)!=9:
            raise ValueError('Need all three folds and regroupings')
        inp,target,rep,pair=key
        null=np.mean([edge_null(p['edge'],n,c.stable_seed(c.SEED,target)) for mode,p in parts],axis=0)
        # Use historical observed rho values after reproduction checks, retaining their exact saved precision.
        values=[float(p['stats']['rsa_rho']) for mode,p in parts];obs=float(np.mean(values))
        means=[float(np.mean([p['observed'] for mode,p in parts if p['regrouping']==r])) for r in range(3)]
        record=dict(zip(KEYS,key),rsa_rho_mean=obs,reader_conditional_p=float((1+np.sum(null>=obs-1e-12))/(n+1)),
            completed_folds=3,completed_regroupings=3,regrouping_min=min(means),regrouping_max=max(means),
            regrouping0_mean=means[0],regrouping1_mean=means[1],regrouping2_mean=means[2],permutations=n,
            mode='held_out_readers',correction_family_size=255)
        for side in ['left','right']:
            counts=[sum(p['stats']['evaluated_samples_'+side] for mode,p in parts if p['regrouping']==r) for r in range(3)]
            if len(set(counts))!=1:raise ValueError('Regrouping sample counts changed; report range instead')
            record['evaluated_samples_'+side]=counts[0]
        prior=history
        for col,value in zip(KEYS,key):prior=prior[prior[col]==value]
        if len(prior)!=1:raise ValueError('Historical summary key mismatch')
        record.update(previous_grouping0_rho=float(prior.iloc[0].rsa_rho_mean),previous_grouping0_p=float(prior.iloc[0].reader_conditional_p))
        rows.append(record)
        for mode,p in parts:details.append(dict(zip(KEYS,key),mode=mode,regrouping=p['regrouping'],**p['stats']))
        if number%15==0:print(f'JOINT PERMUTATION TEST {number}/255: all nine scores combined',flush=True)
    frame=pd.DataFrame(rows)
    frame['holm_p']=c.corrected_p(frame.reader_conditional_p,'holm');frame['bh_fdr_q']=c.corrected_p(frame.reader_conditional_p,'bh')
    store.bytes('heldout_summary.csv',frame.to_csv(index=False).encode())
    store.bytes('regrouping_details.csv',pd.DataFrame(details).to_csv(index=False).encode())
    return frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thesis-root',type=Path,required=True)
    parser.add_argument('--free-drive-bytes',type=int,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    import tempfile,fcntl
    lock=Path(tempfile.gettempdir(),'cross-dataset-rsa-regroup.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=args.thesis_root/'Results/word_sentiment_eeg/cross_dataset_rsa_task1'
    manifest=old.read(source/'complete.json')
    original_protocol=old.read(verify(source,manifest,'protocol.json'))
    for filename in ['scripts/cross_dataset_rsa.py','scripts/cross_dataset_rsa_core.py']:
        if file_digest(ROOT/filename)!=original_protocol['code'][filename]:
            raise ValueError('Original scientific code changed: '+filename)
    if manifest['status']!='completed':raise ValueError('Original completed run required')
    verify(source,manifest,'heldout_summary.csv')
    store=ImmutableStore(source.parent/'cross_dataset_rsa_task1_regrouped_v2',CAP)
    protocol=dict(version=1,source_complete_sha256=file_digest(source/'complete.json'),permutations=PERMUTATIONS,
        retest_code_sha256=file_digest(Path(__file__)),source_core_sha256=file_digest(ROOT/'scripts/cross_dataset_rsa_core.py'),
        statistic='Equal-weight mean of 3 reader folds x 3 regroupings; reader-consistent class maps in every null draw',
        correction='Holm and BH over the same 255 primary comparisons',
        counts='Sum of three folds once per regrouping; not tripled across reused regroupings',
        limitations=old.SPEC['limitations'],budget=CAP)
    store.json('protocol.json',protocol)
    if (store.root/'complete.json').exists():
        for rel,sha in old.read(store.root/'complete.json')['checksums'].items():
            if file_digest(store.root/rel)!=sha:raise ValueError('Retest output changed: '+rel)
        print('KEEP COMPLETED REGROUPING TEST: outputs verified',flush=True);return
    if args.free_drive_bytes<max(0,CAP-store.used):raise OSError('Reserve at most15MB for compact retest outputs')
    if len(list((store.root/'edges').glob('*/*/*.json.gz')))!=60:
        if sys.platform=='darwin':raise SystemExit('Preparation needs cloud feature caches and saved models; no Mac download/training')
        import torch
        if args.device=='cuda' and not torch.cuda.is_available():raise SystemExit('Select T4 GPU. No extraction/training starts.')
        prepare(args.thesis_root,source,manifest,store,args.device)
    frame=combine(source,store)
    store.json('complete.json',dict(status='completed',finished_at_utc=datetime.now(timezone.utc).isoformat(),comparisons=len(frame),
        source_complete_sha256=protocol['source_complete_sha256'],checksums={str(p.relative_to(store.root)):file_digest(p) for p in store.root.rglob('*')
            if p.is_file() and p.name not in ['complete.json','runtime_status.json']}))
    print('COMPLETE: 255 new joint p-values; source outputs untouched.',flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):main()
