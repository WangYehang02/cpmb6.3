"""Local edge discrepancy on angular graphs, with no access to labels."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sources.ziqia.data import load_graph, save_arrays, GRAPHS, sha256


def midrank(x):
    return (rankdata(x)-1)/(len(x)-1) if len(x)>1 else np.full(len(x),0.5)


def edge_residual(x, edges):
    # Row normalization before comparisons. Blocked gather even on sparse bag-of-words.
    norm = np.sqrt(np.einsum('ij,ij->i', x, x, dtype=np.float64))
    unit = x / np.where(norm>0,norm,1).astype(np.float32)[:,None]
    src,dst = edges[:,edges[0]!=edges[1]]
    if not len(src):
        return np.full(len(x),0.5)
    cos = np.empty(len(src), dtype=np.float32)
    batch = max(1,2000000//x.shape[1])
    for start in range(0,len(src),batch):
        sl = slice(start,start+batch)
        cos[sl] = np.einsum('ij,ij->i',unit[src[sl]],unit[dst[sl]])
    # For unit vectors squared high-pass energy is 2-2*cos.
    # Center the edge rank under the empirical null. Scale a row sum by sqrt(degree).
    degree = np.bincount(dst,minlength=len(x))
    contrast = 0.5-midrank(np.clip(cos,-1,1))
    acc = np.bincount(dst,weights=contrast,minlength=len(x))
    return midrank(acc/np.sqrt(np.maximum(1,degree)))


def load_edge(g,angular,inputs=Path("inputs"),directory=Path("edges")):
    if not angular:
        return None
    path = directory/(g+".npz")
    code = sha256(Path(__file__))
    digest = GRAPHS[g]["input_sha256"]
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if str(z['code'])==code and str(z['graph'])==digest:
                return z['residual']
    x,e = load_graph(g, inputs)
    values = edge_residual(x,e)
    save_arrays(path,code=code,graph=digest,residual=values)
    return values
