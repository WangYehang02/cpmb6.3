"""Compare global candidates on archived checkpoints. Never selects by dataset or seed."""
from compare import *
def main():
    opts={}
    for w in [0.,.05,.125]:
        for e in [1.,1.5,2.]:
            for b in [.5,1.]:
                opts[f'{w}_{e}_{b}']=dict(base=w,energy_weight=e,edge_weight=b,power=1.)
    rows=[]
    for g in GRAPHS:
        y=load_labels(g,Path("labels"))
        for s in SEEDS:
            with np.load(f"cache/{g}_s{s}.npz") as file:
                a=dict(file)
            ang = json.loads(str(a["info"]))["reference_type"]=="angular"
            f=Fusion(a,load_edge(g,ang))
            cache={}
            for k,kw in opts.items():
                for ab in ["","latent_shift"]:
                    sig=(ab,kw["base"],kw["energy_weight"] if (ang or not f.predictable) else 0,kw["edge_weight"] if ang else 0)
                    if sig not in cache:
                        score,diag = f.score(ab,**kw)
                        cache[sig]=metrics(y,score)
                    rows.append(dict(dataset=g,seed=s,method=k,arm=ab or "full",**cache[sig]))
    write(Path("experiments/v3/select.csv"),rows)
    for k in opts:
        v=np.array([[r['auroc'],r['ap']] for r in rows if r['method']==k]).reshape(-1,2,2)
        print(k,*v[:,0].mean(0).round(5),*((v[:,0]-v[:,1]).mean(0).round(5)))
if __name__=="__main__":main()
