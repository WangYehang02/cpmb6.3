"""Matched test of the hidden flow against the graph centroid and direct reconstruction.
Only the base endpoint changes. Same frozen AE, shift, scoring code, graph and process.
"""
import argparse,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import infer
from extract import collect, highpass_contexts, ROOT, save_arrays, sha256

@torch.no_grad()
def extra(runtime,h,latent,center):
    arrays=collect(runtime,h,latent,center)
    graph,model=runtime["graph"],runtime["model"]
    edge=graph.edge_index
    i=torch.arange(len(h),device=h.device,dtype=edge.dtype)
    ego=model.ae.shared_encoder(graph.x,torch.stack([i,i]))
    offset=highpass_contexts(h,ego,edge,graph.x,{"egoonly_uniform"})["egoonly_uniform"].double()*.25
    alpha=runtime["cfg"]["inference"]["score_smoothing_alpha"]
    for arm,z in [("center_corrected",center+offset),("direct_corrected",h.double()+offset)]:
        q=runtime["decode"](z.float().contiguous())
        arrays[arm+"_q"]=q.cpu().numpy()
        arrays[arm]=runtime["smooth"](q,edge,alpha,q.device).cpu().numpy()
    return arrays

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("seed",type=int)
    p.add_argument("--inputs",type=Path,default=ROOT/"inputs")
    p.add_argument("--geometry-dir",type=Path,default=ROOT/"geometry")
    p.add_argument("--out",type=Path,default=ROOT/"matched")
    args=p.parse_args()
    key=f"{args.dataset}_s{args.seed}"
    args.out.mkdir(exist_ok=True,parents=True)
    with patch.object(infer,"collect",extra):
        a,meta=infer.infer(args,ROOT/"weights"/key,args.out)
    path=args.out/(key+".npz")
    save_arrays(path,**a)
    meta.update(sha256=sha256(path),matched=sha256(Path(__file__)))
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2))

if __name__=="__main__":
    main()
