"""Joint-regroup null matches brute-force matrix-cell calculation exactly."""
from pathlib import Path
import sys
import tempfile
import gzip
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import cross_dataset_rsa_core as c
import cross_dataset_rsa_regroup_test as r
rng=np.random.default_rng(81)
for classes in [2,3]:
    rows=[]
    for dataset in ['teco','zuco']:
        for subject in range(4):
            for label in range(classes):
                for group in range(2):
                    rows.append(dict(dataset=dataset,reader=f'{dataset}/{subject}',label=label,
                        source_keys=[f'{dataset}/{label}/{group}']))
    gm=pd.DataFrame(rows)
    vectors=rng.normal(size=(len(gm),12))+gm.label.to_numpy()[:,None]*rng.normal(size=(1,12))
    for metric in ['pearson','cosine']:
        for left,right in [('teco','teco'),('zuco','zuco'),('teco','zuco')]:
            stats,brute,_=c.rsa_case(vectors,gm,left,right,metric,127,17)
            edge=r.rank_edges(vectors,gm,left,right,metric)
            fast=r.edge_null(edge,127,17)
            np.testing.assert_allclose(fast,brute,rtol=0,atol=2e-14)
            # Repeating one grouping cannot manufacture independent evidence.
            np.testing.assert_allclose(np.mean([fast,fast,fast],axis=0),brute,rtol=0,atol=2e-14)
            # Row order never changes the reader-level class maps.
            order=rng.permutation(len(gm));shuffled=gm.iloc[order].reset_index(drop=True)
            other=r.edge_null(r.rank_edges(vectors[order],shuffled,left,right,metric),127,17)
            np.testing.assert_allclose(other,brute,rtol=0,atol=2e-14)
            if left!=right:
                # Independently calculated non-identical regroupings: mean each DRAW, not p-values.
                alt=vectors+rng.normal(scale=.3,size=vectors.shape)
                s2,n2,_=c.rsa_case(alt,gm,left,right,metric,127,17)
                joint=(fast+r.edge_null(r.rank_edges(alt,gm,left,right,metric),127,17))/2
                np.testing.assert_allclose(joint,(brute+n2)/2,rtol=0,atol=2e-14)
                obs=(stats['rsa_rho']+s2['rsa_rho'])/2
                assert (1+np.sum(joint>=obs-1e-12))/128==(1+np.sum((brute+n2)/2>=obs-1e-12))/128
print('PASS: binary/three-class; all dataset panels; Pearson/cosine; compact rank null equals brute force; shared reader maps; dependent regrouping mean test.')
