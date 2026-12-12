"""Small global alternatives on the 75 historic-weight pairs. No fresh model labels."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from edge import load_edge
from fusion import Fusion
from evaluate import metrics,write,GRAPHS,SEEDS,load_labels

def main():
    rows=[]
    options = {"base":{},"energyX1.5":{"energy_weight":1.5},"energyX2":{"energy_weight":2.},
               "edgeX1":{"edge_weight":1.},"edgeX2":{"edge_weight":2.},"edgeX3":{"edge_weight":3.},
               "linear":{"power":1.},"power4":{"power":4.},"floor":{"base":.05},
               "noShift":{"remove":"latent_shift"},"noFlow":{"remove":"flow"},"centroid":{"remove":"centroid"}}
    for g in GRAPHS:
        y=load_labels(g,Path("labels"))
        for s in SEEDS:
            with np.load(f"cache/{g}_s{s}.npz") as file:
                a=dict(file)
            ang = json.loads(str(a["info"]))["reference_type"]=="angular"
            f=Fusion(a,load_edge(g,ang))
            cache={}
            for k,kw in options.items():
                score,diag = f.score(**kw)
                h = score.tobytes()
                if h not in cache: cache[h] = metrics(y,score)
                rows.append(dict(dataset=g,seed=s,method=k,**cache[h]))
        print(g,*[round(np.mean([v[t] for v in rows if v['method']=="base" and v['dataset']==g]),3) for t in ('auroc','ap')],flush=True)
    write(Path("experiments/v3/compare.csv"),rows)
    for k in options:
        print(k,*[round(np.mean([v[t] for v in rows if v['method']==k]),5) for t in ('auroc','ap')])
if __name__=="__main__":main()
