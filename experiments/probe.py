"""Development diagnostics. Use only the previous experiment's six development graphs."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score, average_precision_score
from sources.ziqia.data import load_graph, load_labels
DEV = ["books","reddit","facebook","amazon","elliptic","cora"]

def r(x):
    return (rankdata(x)-1)/(len(x)-1)

def units(z):
    return z / np.maximum(1e-10, np.linalg.norm(z,axis=1,keepdims=True))

def probes(x,e):
    src,dst=e[:,e[0]!=e[1]]
    n=len(x)
    a=csr_matrix((np.ones(len(dst)),(dst,src)),shape=(n,n))
    d=np.bincount(dst,minlength=n).astype(float)
    def avg(v):
        return a@v / np.maximum(1,d)
    z=units(x)
    svd=units(TruncatedSVD(n_components=min(64,x.shape[1]-1),random_state=1729,n_iter=7).fit_transform(csr_matrix(z)))
    values={}
    for name,v in [('raw',z),('svd',svd)]:
        sim=np.empty(len(src))
        for i in range(0,len(src),1024):
            ix=slice(i,i+1024)
            sim[ix]=np.einsum("ij,ij->i",v[src[ix]],v[dst[ix]])
        mean=np.bincount(dst,sim,minlength=n)/np.maximum(1,d)
        contrast=np.median(mean[d>0])-mean
        contrast[d==0]=0
        norm=np.linalg.norm(a@v,axis=1)
        off=np.divide(mean*d,norm,out=np.zeros(n),where=norm>0)
        diff=0.5-r(sim)
        mass=np.bincount(dst,diff,minlength=n)/np.maximum(1,d)
        sh=contrast*np.sqrt(d)
        values.update({name+'-avg':-mean, name+'-off':-off, name+'-sqrt':sh, name+'-edge':mass*np.sqrt(d),
                       name+'-sum':contrast*d, name+'-ngb':avg(sh), name+'-mix':sh+avg(sh)})
    return values

def metric(y,x):
    m=y>=0
    return np.array([roc_auc_score(y[m],x[m]),average_precision_score(y[m],x[m])])*100

if __name__=="__main__":
    for g in DEV:
        y=load_labels(g,Path('labels'))
        a=dict(np.load(f'cache/{g}_s0.npz'))
        info=json.loads(str(a['info']))
        p={k:a[k] for k in 'parent_ae parent_flow parent_shift ae flow centroid mid gap energy degree reference anchor'.split()}
        if info['reference_type']=='angular':
            p.update(probes(*load_graph(g,Path("inputs"))))
        print(g)
        for k,z in p.items():
            m=metric(y,z)
            if m[0]<50: z=-z
            comb = .5*r(a['parent_shift'])+.5*r(z)
            print(f"{k:15}",*(f"{v:6.2f}" for v in [*m,*metric(y,z),*metric(y,comb)]))
