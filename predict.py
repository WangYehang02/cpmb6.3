"""Create label-free predictions for one pair or the full grid on CPU."""
import argparse
import json
from pathlib import Path
import numpy as np
from edge import load_edge
from fusion import Fusion
from sources.ziqia.data import GRAPHS, SEEDS, save_arrays, sha256, write_atomic

ROOT = Path(__file__).resolve().parent
ARMS = {
    "full": ("融合模型", "fusion"),
    "parent_ae": ("自洽 AE", "parent"),
    "parent_flow": ("FMGAD-H", "parent"),
    "direct": ("去 AE 直接读出", "ablation"),
    "flow": ("去流生成路径", "ablation"),
    "adaptive": ("固定等权融合", "ablation"),
    "residual": ("去全部高通残差", "ablation"),
    "latent_shift": ("去解码前残差修正", "ablation"),
    "energy": ("去潜空间残差能量", "ablation"),
    "edge": ("去边残差聚合", "ablation"),
    "polarity": ("去极性翻转", "ablation"),
    "reference": ("去参考分数加和", "ablation"),
    "anchor": ("去特征锚点", "ablation"),
    "smoothing": ("去图平滑", "ablation"),
    "anchor_mix": ("仅去锚点末端融合", "control"),
    "agreement": ("修正须提升两路一致性", "control"),
    "always_smooth": ("沿用原图平滑配置", "control"),
    "centroid": ("未修正质心替代生成路径", "control"),
    "parent_shift": ("原评分头加残差修正", "control"),
    "simple": ("两父模型末端平均秩", "control"),
}
def predict(g,seed,folder,dest,inputs,edges):
    key = f"{g}_s{seed}"
    src = folder/f"{key}.npz"
    receipt = json.loads(src.with_suffix(".json").read_bytes())
    if (receipt["dataset"],receipt["seed"],receipt["input_sha256"],receipt["labels_read"],receipt["sha256"]) != (
            g,seed,GRAPHS[g]["input_sha256"],False,sha256(src)):
        raise ValueError(f"Input mismatch {src}")
    with np.load(src, allow_pickle=False) as data:
        a = dict(data)
    angular = json.loads(str(a["info"]))["reference_type"]=="angular"
    residual = load_edge(g,angular,inputs,edges)
    model = Fusion(a,residual)
    values = {}
    details = {}
    for arm in ARMS:
        if arm.startswith("parent_"):
            values[arm]=a[arm]
        elif arm=="simple":
            values[arm]=(model.read("parent_ae")+model.read("parent_flow"))/2
        else:
            values[arm],details[arm]=model.score("" if arm=="full" else arm)
        if values[arm].shape!=(GRAPHS[g]["nodes"],) or not np.isfinite(values[arm]).all():
            raise ValueError((key,arm))
    path = dest/f"{key}.npz"
    save_arrays(path,**values)
    report = dict(dataset=g,seed=seed,sha256=sha256(path),input_sha256=receipt["input_sha256"],
                  features_sha256=receipt["sha256"],labels_read=False,geometry=model.info,details=details,
                  code={k:sha256(ROOT/k) for k in ["fusion.py","edge.py","predict.py"]})
    write_atomic(path.with_suffix(".json"),lambda t:t.write_text(json.dumps(report,indent=2,allow_nan=False)))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",choices=["refit","replay"],nargs="+",default=["refit","replay"])
    p.add_argument("--datasets",choices=GRAPHS,nargs="+",default=list(GRAPHS))
    p.add_argument("--seeds",choices=SEEDS,type=int,nargs="+",default=SEEDS)
    p.add_argument("--inputs",type=Path,default=ROOT/"inputs")
    p.add_argument("--edges",type=Path,default=ROOT/"edges")
    p.add_argument("--out",type=Path,default=ROOT/"scores")
    args=p.parse_args()
    for run in args.runs:
        for g in args.datasets:
            for s in args.seeds:
                predict(g,s,ROOT/("cache" if run=="replay" else run),args.out/run,args.inputs,args.edges)
            print(run,g,flush=True)
