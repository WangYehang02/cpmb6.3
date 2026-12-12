"""Run frozen CUDA inference for one graph and seed, including all ablations.

Example: python infer.py books 0 --out inference
Read weights/books_s0/{receipt.json,ae.pt,flow.pt} and write inference/books_s0.npz
and its JSON receipt. The "full" array contains the fused per-node scores.
Intermediate statistics are kept in inference/features/books_s0/.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

import edge
import predict
from extract import GRAPHS, ROOT, SEEDS, archive, collect, replay, save_arrays, sha256


def restore(module, checkpoint, expected_file, expected_state):
    from ae_reconstruction import state_sha

    if sha256(checkpoint) != expected_file:
        raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    module.load_state_dict(state["state_dict"], strict=True)
    if state_sha(module) != expected_state:
        raise ValueError(f"Restored state mismatch: {checkpoint}")
    module.eval().requires_grad_(False)


@torch.no_grad()
def infer(args, weights, work):
    detector = ROOT / "sources" / "detector"
    sys.path[:0] = list(map(str, (detector, detector / "method", detector / "followup")))
    import run as release
    import ae_reconstruction
    from train_hidden_free import hidden_target
    from train_free_aux import array_record

    g, seed = args.dataset, args.seed
    manifest = detector / "bundle_manifest.json"
    if sha256(manifest) != archive.MANIFEST_SHA:
        raise ValueError("Unexpected detector release")
    bundle = archive.read(manifest)
    record = bundle["graphs"][g]
    release.file_sha256 = sha256  # streaming equivalent for Python 3.8
    for name, digest in bundle["files"].items():
        release.checked_file(detector, name, digest)
    config = detector / "configs" / f"{g}.json"
    cfg = archive.read(config)
    receipt = weights / "receipt.json"
    fit = archive.read(receipt)
    expected = dict(status="complete", candidate="hidden_only_cached_free", dataset=g, seed=seed,
                    nodes=record["nodes"], input_sha256=GRAPHS[g]["input_sha256"],
                    bundle_manifest_sha256=archive.MANIFEST_SHA, config_sha256=sha256(config),
                    backend=cfg["runtime"]["backend"], new_ae_fits=1, new_flow_fits=1,
                    new_conditional_fits=0, labels_read=False)
    for field, value in expected.items():
        if fit[field] != value:
            raise ValueError(f"Training receipt mismatch: {field}")
    if (fit["scoring"]["noise_seed"] != replay.SAMPLE_SEED or
            fit["scoring"]["sampler_steps"] != cfg["inference"]["sample_steps"]):
        raise ValueError("Training and replay sampling settings differ")
    x, edges, input_hash, _ = release.verify_input(args.inputs / f"{g}.npz", record)
    if input_hash != fit["input_file_sha256"]:
        raise ValueError("Input file differs from the training run")
    geometry = None
    if fit["geometry_source"] == "frozen_external":
        geometry = release.load_geometry(args.geometry_dir, g, record)
        if geometry is None or fit["geometry_sha256"] != record["geometry"]["geometry_sha256"]:
            raise ValueError("Geometry differs from the training run")
    elif fit["geometry_source"] != "recomputed_from_graph" or fit["geometry_sha256"] is not None:
        raise ValueError("Unrecognized geometry source")

    def load_ae(model, graph, output, **kwargs):
        restore(model.ae, weights / "ae.pt", fit["ae_checkpoint_sha256"], fit["ae_state_sha256"])
        return dict(selected_state_sha256=fit["ae_state_sha256"])

    # Reuse the training backends and graph construction, bypassing the AE trainer.
    with patch.object(ae_reconstruction, "train_new_ae", load_ae):
        runtime = release.construct(seed, cfg, x, edges, geometry, detector / "backbone",
                                    work, time.time() + 3600)
    del x, edges
    model, graph = runtime["model"], runtime["graph"]
    target, mean, scale = hidden_target(runtime, {}, {})
    _, h, _ = model._build_z(graph.x, graph.edge_index)
    width = model.hid_dim
    velocity = runtime["MLPFlowMatching"](width, dim_t=512, cond_dim=None)
    model.dm = runtime["FlowMatchingModel"](velocity, width).cuda()
    restore(model.dm, weights / "flow.pt", fit["checkpoint_sha256"], fit["final_state_sha256"])
    latent = replay.sample(runtime, model.dm, target).double() * scale + mean
    center = target.double().mean(dim=0, keepdim=True) * scale + mean
    arrays = collect(runtime, h, latent, center)
    # Floating-point reductions can vary across backends even with identical weights.
    provenance = dict(dataset=g, seed=seed, labels_read=False, new_ae_fits=0, new_flow_fits=0,
                      input_sha256=fit["input_sha256"], geometry_sha256=fit["geometry_sha256"],
                      training_receipt_sha256=sha256(receipt), ae_checkpoint_sha256=fit["ae_checkpoint_sha256"],
                      checkpoint_sha256=fit["checkpoint_sha256"], noise_seed=replay.SAMPLE_SEED,
                      parent_flow_bitwise_match=array_record(arrays["parent_flow"]) == fit["array"],
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                      script_sha256=sha256(Path(__file__)), export_script_sha256=sha256(ROOT / "extract.py"))
    return arrays, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=GRAPHS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--geometry-dir", type=Path, default=ROOT / "geometry")
    parser.add_argument("--out", type=Path, default=ROOT / "inference")
    args = parser.parse_args()
    key = f"{args.dataset}_s{args.seed}"
    out = args.out.resolve()
    for path in (ROOT / "refit", ROOT / "cache", ROOT / "scores", args.weights, args.inputs, args.geometry_dir):
        if path.resolve() in (out, *out.parents):
            parser.error(f"Choose a separate output directory outside {path}")
    if any((out / (key + ext)).exists() for ext in (".json", ".npz")):
        parser.error(f"Existing predictions for {key} in {out}, choose another --out")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the frozen detector")
    work = out / "features" / key
    work.mkdir(parents=True, exist_ok=False)
    arrays, provenance = infer(args, args.weights / key, work)
    features = work / f"{key}.npz"
    save_arrays(features, **arrays)
    provenance["sha256"] = sha256(features)
    features.with_suffix(".json").write_text(json.dumps(provenance, indent=2, allow_nan=False), encoding="utf-8")
    # Both prediction modules import the Python 3.11 hashlib.file_digest wrapper by value.
    with patch.object(predict, "sha256", sha256), patch.object(edge, "sha256", sha256):
        report = predict.predict(args.dataset, args.seed, work, out, args.inputs, work / "edges")
    print(json.dumps(dict(scores=str(out / f"{key}.npz"), sha256=report["sha256"],
                          parent_flow_bitwise_match=provenance["parent_flow_bitwise_match"])), flush=True)


if __name__ == "__main__":
    main()
