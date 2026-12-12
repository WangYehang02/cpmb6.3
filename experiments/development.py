"""Candidate analysis only on the six prior development graphs and seeds 0,1,2.
Diagnostics use labels solely to evaluate precomputed scores.
"""
from probe import DEV,metric
import numpy as np
import json,csv
from pathlib import Path
from edge import load_edge
from fusion import Fusion
from sources.ziqia.data import load_labels

def evaluate():
    variants = {k:(k,{}) for k in ["","direct","flow","residual","energy","edge","latent_shift","adaptive","polarity","reference","anchor","smoothing","centroid"]}
    for field,values in dict(base=[0,.25,.5],energy_weight=[.5,2,3],edge_weight=[.5,2,3],power=[1.,4.]).items():
        for v in values:
            variants[f"{field}={v}"]=("",{field:v})
    rows=[]
    for g in DEV:
        y=load_labels(g,Path("labels"))
        values=[]
        for seed in [0,1,2]:
            with np.load(f"cache/{g}_s{seed}.npz") as file:
                a=dict(file)
            angular = json.loads(str(a["info"]))["reference_type"]=="angular"
            f=Fusion(a,load_edge(g,angular))
            if seed==0:print(g,f.score()[1],flush=True)
            seen={}
            def compute(score):
                key=score.tobytes()
                if key not in seen: seen[key]=metric(y,score)
                return seen[key]
            v={k:compute(a[k]) for k in ["parent_ae","parent_flow","parent_shift"]}
            for k,(ab,params) in variants.items():
                v[k or "fusion"]=compute(f.score(ab,**params)[0])
            values.append(v)
            rows.extend([dict(graph=g,seed=seed,variant=k,auroc=m[0],ap=m[1]) for k,m in v.items()])
        print(" ".join(f"{k:>13}" for k in v)[:160])
        for j in range(2): print(" ".join(f"{np.mean([z[k][j] for z in values]):13.3f}" for k in v)[:160])
    with open('experiments/development.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for k in v:
        print(f"{k:20}",*(round(np.mean([row[m] for row in rows if row['variant']==k]),4) for m in ['auroc','ap']))

if __name__=="__main__":
    evaluate()
