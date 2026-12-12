"""Recompute paired node statistics from the same frozen AE and hidden flow.
No access to evaluation labels. One process per graph / seed for PyG backend isolation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sources"))
import screen_input as replay
import run_pair as archive
from preprop_input import highpass_contexts
from ziqia.data import GRAPHS, SEEDS, save_arrays
sha256 = archive.digest  # Python 3.8 on the 4090 host
from ziqia.geometry import polarity_score


@torch.no_grad()
def collect(runtime, h, latent, center):
    graph, model, geom = (runtime[k] for k in ("graph", "model", "geometry"))
    x, edge = graph.x, graph.edge_index
    i = torch.arange(len(h), device=x.device, dtype=edge.dtype)
    ego = model.ae.shared_encoder(x, torch.stack([i, i]))
    delta = highpass_contexts(h, ego, edge, x, {"egoonly_uniform"})["egoonly_uniform"]
    arrays = dict(reference=geom.reference, anchor=geom.feature_anchor, degree=geom.degree,
                  info=json.dumps(geom.diagnostics), energy=delta.norm(dim=1).cpu().numpy(),
                  gap=(ego-h).norm(dim=1).cpu().numpy())
    del ego
    alpha = runtime["cfg"]["inference"]["score_smoothing_alpha"]
    def readout(name, z):
        q = runtime["decode"](z.float().contiguous())
        raw = runtime["smooth"](q, edge, alpha, q.device)
        for key, value in [(name, raw), (name+"_q", q)]:
            if value.shape != (len(h),) or not torch.isfinite(value).all():
                raise ValueError(f"Bad values for {key}")
            arrays[key] = value.cpu().numpy()
    readout("ae", h)
    readout("flow", latent)
    readout("shift", latent + 0.25 * delta.double())
    readout("centroid", center.expand_as(h))
    readout("mid", (latent + h) / 2)
    arrays["parent_ae"] = polarity_score(arrays["ae"], geom)
    arrays["parent_flow"] = runtime["geometry_score"](arrays["flow"], geom)[0]
    arrays["parent_shift"] = runtime["geometry_score"](arrays["shift"], geom)[0]
    return arrays


def compute(args):
    args.detector = ROOT/"sources"/"detector"
    args.pair_run = args.archive/"runs"/args.dataset/f"seed_{args.seed}"
    args.checkpoint = args.archive/"ae"/args.dataset/f"s{args.seed}"
    args.historical_ae = None
    runtime, parent, digest, config = replay.setup(args, archive, time.time()+3600)
    from train_hidden_free import hidden_target
    model, graph = runtime["model"], runtime["graph"]
    target, mean, scale = hidden_target(runtime, {}, {})
    _, h, _ = model._build_z(graph.x, graph.edge_index)
    flow_class, velocity = runtime["FlowMatchingModel"], runtime["MLPFlowMatching"]
    flow = flow_class(velocity(model.hid_dim, dim_t=512, cond_dim=None), model.hid_dim).cuda()
    state = torch.load(args.pair_run/"hidden/dm_self.pt", map_location="cpu", weights_only=True)
    flow.load_state_dict(state["state_dict"])
    latent = replay.sample(runtime, flow, target).double() * scale + mean
    center = target.double().mean(dim=0, keepdim=True) * scale + mean
    arrays = collect(runtime, h, latent, center)
    with np.load(args.pair_run/"scores.npz") as saved:
        difference = np.abs(saved["hidden"] - arrays["parent_flow"])
    return arrays, dict(input_sha256=digest, config_sha256=config, ae_state=parent["ae_state_sha256"],
                        flow_sha256=parent["arms"]["hidden"]["checkpoint_sha256"],
                        parent_max_diff=float(difference.max()), parent_mae=float(difference.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=GRAPHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--inputs", type=Path, default=ROOT/"inputs")
    p.add_argument("--geometry-dir", type=Path, default=ROOT/"geometry")
    p.add_argument("--out", type=Path, default=ROOT/"cache")
    args = p.parse_args()
    start = time.monotonic()
    args.output = args.out/"work"/f"{args.dataset}_s{args.seed}_{time.time_ns()}"
    arrays, receipt = compute(args)
    dest = args.out/f"{args.dataset}_s{args.seed}.npz"
    save_arrays(dest, **arrays)
    receipt.update(dataset=args.dataset, seed=args.seed, labels_read=False, gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                   elapsed=time.monotonic()-start, sha256=sha256(dest), script_sha256=sha256(Path(__file__)))
    dest.with_suffix(".json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
