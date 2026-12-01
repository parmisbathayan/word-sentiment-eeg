"""Small, resumable permutation-test primitives. No EEG or model downloads."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os
import numpy as np

VERSION = 'v9_block_permutation_v1'


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def finite(value):
    if isinstance(value, dict):return {str(k):finite(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):return [finite(v) for v in value]
    if isinstance(value, np.generic):value=value.item()
    if isinstance(value, float) and not np.isfinite(value):return None
    return value


class Checkpoints:
    """Immutable result chunks, one per batch/permutation, with a strict new-output cap."""
    def __init__(self, root, budget=50_000_000):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.budget=int(budget)
        self.used=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
    def write(self, relative, data, replace=False):
        path=self.root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and not replace:
            if path.read_bytes()!=data:raise ValueError('Existing checkpoint differs: '+relative)
            return
        previous=path.stat().st_size if path.exists() else 0
        if self.used-previous+len(data)>self.budget:raise OSError('50 MB results cap reached; completed tests retained. No input was changed.')
        temp=path.with_name(path.name+'.tmp');temp.write_bytes(data);os.replace(temp,path)
        self.used+=len(data)-previous
    def json(self, relative, value, replace=False):
        self.write(relative,(json.dumps(finite(value),sort_keys=True,indent=2,allow_nan=False)+'\n').encode(),replace)
    def save_draw(self, batch, index, scores, failures):
        # float64 preserves threshold/tie comparisons on resume.
        score=np.asarray(scores,dtype=np.float64);failed=np.asarray(failures,dtype=bool)
        checksum=sha256(score.tobytes()+failed.tobytes()).hexdigest()
        data=BytesIO();np.savez_compressed(data,scores=score,failures=failed,checksum=np.array(checksum))
        self.write(f'null/{batch}/{index:05d}.npz',data.getvalue())
    def load_draw(self, batch, index, width):
        path=self.root/f'null/{batch}/{index:05d}.npz'
        if not path.is_file():return None
        with np.load(path,allow_pickle=False) as z:
            scores=z['scores'];failed=z['failures']
            if scores.shape!=(width,) or failed.shape!=(width,):raise ValueError('Null checkpoint dimension changed')
            if sha256(scores.tobytes()+failed.tobytes()).hexdigest()!=str(z['checksum']):raise ValueError('Null checkpoint checksum failed')
        return scores,failed


def mc_result(observed, values, planned, alpha=.05):
    values=np.asarray(values,float);values=values[~np.isnan(values)]
    n=len(values);k=int(np.count_nonzero(values>=observed-1e-12))
    if n>planned:raise ValueError('Too many null draws')
    lower=(k+1)/(planned+1);upper=(k+planned-n+1)/(planned+1)
    # Early stop is allowed only when even ALL remaining draws below the observed
    # statistic cannot reach raw p <= alpha. No interim small p is called significant.
    if n==planned:
        return dict(n_permutations=n,exceedances=k,p_mc=(k+1)/(n+1),p_lower=lower,p_upper=upper,
                    p_for_correction=(k+1)/(n+1),status='complete')
    stopped=lower>alpha
    return dict(n_permutations=n,exceedances=k,p_mc=None,p_lower=lower,p_upper=upper,
                p_for_correction=1.,status='early_stop_not_significant' if stopped else 'incomplete')


def adjust(pvalues, method='bh'):
    p=np.asarray(pvalues,float);order=np.argsort(p,kind='stable');ranked=p[order];n=len(p)
    if not n:return p
    if method=='bh':q=np.minimum.accumulate((ranked*n/np.arange(1,n+1))[::-1])[::-1]
    elif method=='holm':q=np.maximum.accumulate(ranked*(n-np.arange(n)))
    else:raise ValueError(method)
    out=np.empty(n);out[order]=np.minimum(q,1.);return out


def source_keys(meta, per_reader=False):
    columns=['dataset','task','sentence_key','word_index']
    if per_reader:columns.insert(2,'subject')
    if not set(columns)<=set(meta):raise ValueError('Source-occurrence identity columns missing')
    return meta[columns].astype(str).agg('/'.join,axis=1).to_numpy()


class BlockLabels:
    """Whole-sentence label-vector permutations, never independent EEG-row shuffles.

    Source targets: all readers of an occurrence get the same shuffled label.
    Reader-specific durations: entire sentence vectors shuffle within each reader.
    Vectors swap only between sentences with the same number of eligible source
    occurrences. This preserves within-vector order/correlation and marginal
    SOURCE-unit class counts. It assumes exchangeability of those sentence blocks;
    it is not a randomized experiment or a test of sentiment beyond covariates.
    """
    def __init__(self, meta, y, target, minimum_blocks=10):
        self.meta=meta;self.y=np.asarray(y);self.target=target;self.blocks=[];self.strata={}
        per_reader=target.startswith('fixation_') and 'occurrence_median' not in target
        keys=source_keys(meta,per_reader);unit_rows={}
        for i,key in enumerate(keys):unit_rows.setdefault(key,[]).append(i)
        for ix in unit_rows.values():
            if len(np.unique(self.y[ix]))!=1:raise ValueError('Target is not invariant at its permutation unit')
        sentences={}
        for key,ix in unit_rows.items():
            i=ix[0];r=meta.iloc[i]
            sentence=(str(r.dataset),str(r.task),str(r.subject) if per_reader else '',str(r.sentence_key))
            sentences.setdefault(sentence,[]).append((float(r.word_index),ix,self.y[i]))
        self.scalar=target=='sentence_length'
        for sentence,units in sorted(sentences.items()):
            units.sort(key=lambda x:x[0]);labels=np.asarray([u[2] for u in units])
            if self.scalar and len(np.unique(labels))!=1:raise ValueError('Sentence-length target varies within sentence')
            block=dict(indices=[u[1] for u in units],labels=labels)
            index=len(self.blocks);self.blocks.append(block)
            stratum=sentence[:3]+(('scalar',) if self.scalar else (len(units),))
            self.strata.setdefault(stratum,[]).append(index)
        self.movable=sum(len(ix) for ix in self.strata.values() if len(ix)>1 and
                         len({tuple(self.blocks[i]['labels']) for i in ix})>1)
        if self.movable<minimum_blocks:
            raise ValueError(f'Only {self.movable} exchangeable sentence blocks; need {minimum_blocks}. No row-shuffle fallback.')
    def draw(self, seed):
        rng=np.random.default_rng(seed);out=self.y.copy()
        for ix in self.strata.values():
            perm=rng.permutation(ix)
            for dst,src in zip(ix,perm):
                labels=self.blocks[src]['labels']
                if self.scalar:labels=np.repeat(labels[0],len(self.blocks[dst]['indices']))
                for rows,label in zip(self.blocks[dst]['indices'],labels):out[rows]=label
        return out
    @property
    def description(self):
        return dict(scheme='sentence_scalar_shuffle' if self.scalar else 'whole_sentence_vectors_with_equal_eligible_length',
                    blocks=len(self.blocks),movable_blocks=self.movable,
                    assumption='exchangeability within the declared sentence-block strata; source roster held fixed')


class ReaderLabels:
    """Shuffle whole reader/sentence label blocks within each shared source sentence."""
    def __init__(self,meta,y,minimum_blocks=10):
        self.y=np.asarray(y);self.blocks=[]
        for _,g in meta.groupby(['dataset','task','sentence_key'],sort=True):
            blocks=[v.index.to_numpy() for _,v in g.groupby('subject',sort=True)]
            if any(len(np.unique(self.y[ix]))!=1 for ix in blocks):raise ValueError('Reader label changes within reader/sentence')
            if len(blocks)>1:self.blocks.append(blocks)
        if len(self.blocks)<minimum_blocks:raise ValueError('Too few exchangeable multi-reader sentence blocks')
    def draw(self,seed):
        rng=np.random.default_rng(seed);out=self.y.copy()
        for blocks in self.blocks:
            labels=np.asarray([self.y[ix[0]] for ix in blocks]);labels=rng.permutation(labels)
            for ix,label in zip(blocks,labels):out[ix]=label
        return out
    @property
    def description(self):return dict(scheme='reader_label_blocks_within_source_sentence',movable_blocks=len(self.blocks),
        assumption='reader/sentence blocks exchangeable under no stable recording-identity association; tests session decoding, not independent-day identity')


class TaskLabels:
    """Exchange entire reading-task recording labels within each reader."""
    def __init__(self,meta,y,minimum_blocks=10):
        self.y=np.asarray(y);self.blocks=[]
        for _,g in meta.groupby(['dataset','subject'],sort=True):
            blocks=[part.index.to_numpy() for _,part in g.groupby('task',sort=True)]
            if any(len(np.unique(self.y[ix]))!=1 for ix in blocks):raise ValueError('Task label changes within a recording')
            if len(blocks)>1:self.blocks.append(blocks)
        if len(self.blocks)<minimum_blocks:raise ValueError('Too few exchangeable multi-task readers')
    def draw(self,seed):
        rng=np.random.default_rng(seed);out=self.y.copy()
        for blocks in self.blocks:
            labels=rng.permutation([self.y[ix[0]] for ix in blocks])
            for ix,label in zip(blocks,labels):out[ix]=label
        return out
    @property
    def description(self):return dict(scheme='whole_task_recording_labels_within_reader',movable_blocks=len(self.blocks),
        assumption='recording conditions exchangeable within reader under the null; task, text and session remain confounded')


def swap_pairs(meta,post,pre,seed):
    """Swap first/second together for every pair/reader sharing a source sentence."""
    rng=np.random.default_rng(seed);keys=meta[['dataset','task','sentence_key']].astype(str).agg('/'.join,axis=1)
    choices={k:bool(rng.integers(2)) for k in sorted(keys.unique())}
    mask=keys.map(choices).to_numpy(bool);a=post.copy();b=pre.copy()
    a[mask]=a[mask,::-1];b[mask]=b[mask,::-1];return a,b
