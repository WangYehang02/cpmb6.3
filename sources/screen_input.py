"""Screen graph-reference lifts, then train an H-width flow on shifted latent targets."""

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_VARIANTS = ("uniform:0.25", "uniform:0.5", "uniform:1",
                    "reliable:0.25", "reliable:0.5", "reliable:1")
SAMPLE_SEED = 1729


def variant(text):
    name, sep, fraction = text.partition(":")
    try:
        strength = Decimal(fraction)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("Expected a context name and strength such as reliable:0.25") from error
    if (not sep or not re.fullmatch("[a-z][a-z0-9_]*", name) or not strength.is_finite()
            or not Decimal("-2") <= strength <= Decimal("2") or not strength):
        raise argparse.ArgumentTypeError("Context strength must be finite, nonzero, and in [-2,2]")
    suffix = format(strength.normalize(), "f").replace("-", "n").replace(".", "")
    return name + "_" + suffix, name, float(strength)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["screen", "train"])
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    for name in ("detector", "inputs", "output", "pair-run", "checkpoint"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("historical-ae", "geometry-dir", "archive-helper"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--variants", type=variant, nargs="+", default=list(map(variant, DEFAULT_VARIANTS)))
    parser.add_argument("--shuffle-control", action="store_true")
    parser.add_argument("--wall-seconds", type=int, default=14400)
    args = parser.parse_args()
    if args.wall_seconds <= 0 or len({a[0] for a in args.variants}) != len(args.variants):
        parser.error("Wall time must be positive and variants unique")
    return args


def archive_helper(explicit):
    candidates = [explicit, ROOT / "run_pair.py",
                  ROOT.parent / "fmgad_release_residual_20261207/run_pair.py",
                  ROOT.parent / "residual_ablation_latest_20261207/run_pair.py"]
    for candidate in candidates:
        if candidate and candidate.is_file():
            sys.path.insert(0, str(candidate.resolve().parent))
            import run_pair
            return run_pair
    raise FileNotFoundError("Use --archive-helper to locate the December 7 run_pair.py")


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def setup(args, archive, deadline):
    detector_root = args.detector.resolve()
    sys.path[:0] = [str(detector_root), str(detector_root / "method"), str(detector_root / "followup")]
    import run as release
    import ae_reconstruction

    manifest_path = detector_root / "bundle_manifest.json"
    archive.verify(archive.digest(manifest_path) == archive.MANIFEST_SHA, "Wrong detector manifest")
    manifest = archive.read(manifest_path)
    registration = manifest["graphs"][args.dataset]
    release.file_sha256 = archive.digest
    for name, sha in manifest["files"].items():
        release.checked_file(detector_root, name, sha)
    config_path = detector_root / "configs" / (args.dataset + ".json")
    cfg = archive.read(config_path)
    archive.verify(cfg["dataset"] == args.dataset and args.seed in manifest["seeds"], "Unknown registered pair")
    x, edge, input_sha, _ = release.verify_input(args.inputs / (args.dataset + ".npz"), registration)
    if registration.get("geometry") and args.geometry_dir is None:
        raise ValueError("Registered frozen geometry needs --geometry-dir")
    geometry = release.load_geometry(args.geometry_dir, args.dataset, registration) if args.geometry_dir else None
    parent = archive.read(args.pair_run / "receipt.json")
    if (parent["status"] != "complete" or parent["labels_read"] is not False
            or (parent["dataset"], parent["seed"]) != (args.dataset, args.seed)
            or parent["commit"] != archive.COMMIT or parent["nodes"] != registration["nodes"]
            or parent["input_file_sha256"] != input_sha or parent["config_sha256"] != archive.digest(config_path)):
        raise ValueError("Baseline run disagrees with the registered graph and config")
    for path, expected_sha in (
            (args.pair_run / "scores.npz", parent["scores_sha256"]),
            (args.pair_run / "hidden/dm_self.pt", parent["arms"]["hidden"]["checkpoint_sha256"])):
        archive.verify(archive.digest(path) == expected_sha, "Corrupt baseline artifact: " + str(path))
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["FMGAD_REUSE_CHECKPOINTS"] = "0"
    with patch.object(ae_reconstruction, "train_new_ae", archive.ae_loader(args, cfg)):
        runtime = release.construct(args.seed, cfg, x, edge, geometry, detector_root / "backbone", args.output, deadline)
    archive.verify(runtime["ae_record"]["selected_state_sha256"] == parent["ae_state_sha256"], "Baseline AE differs")
    return runtime, parent, input_sha, archive.digest(config_path)


def standardized(values):
    """Use the release flow's sample standard deviation and ±10 clipping."""
    values = values.double()
    shifted = values - values[:1]
    center = values[:1] + shifted.mean(dim=0, keepdim=True)
    scale = shifted.std(dim=0, keepdim=True, unbiased=len(values) > 1) + 1e-8
    return ((values - center) / scale).clamp(-10., 10.).float(), center, scale


def normalized_noise(dtype, shape, device):
    n, width = shape
    generator = torch.Generator(device=device).manual_seed(SAMPLE_SEED)
    return torch.randn((n, 2 * width), dtype=dtype, device=device, generator=generator)[:, :width].contiguous()


@torch.no_grad()
def sample(runtime, flow, target):
    flow.eval()
    noise = normalized_noise(target.dtype, target.shape, target.device)
    generated = runtime["detector"].sample_flow_matching(
        flow.velocity_fn, noise, num_steps=runtime["cfg"]["inference"]["sample_steps"])
    if generated.shape != target.shape or not torch.isfinite(generated).all():
        raise ValueError("Invalid integrated latent")
    return generated


@torch.no_grad()
def readout(runtime, latent, name, results, arrays):
    graph = runtime["graph"]
    raw = runtime["decode"](latent.float().contiguous())
    smoothed = runtime["smooth"](raw, graph.edge_index,
        runtime["cfg"]["inference"]["score_smoothing_alpha"], raw.device).cpu().numpy()
    score, geometry = runtime["geometry_score"](smoothed, runtime["geometry"])
    n = len(graph.x)
    if any(value.shape != (n,) or not np.isfinite(value).all() for value in (smoothed, score)):
        raise ValueError("Nonfinite or invalid anomaly score")
    arrays[name] = score
    results[name] = {"score_array_sha256": array_digest(score),
                     "smoothed_error_sha256": array_digest(smoothed), "geometry": geometry}


def initialize(runtime, seed, hidden_api, state_sha, expected):
    from historical_runtime import seed_all

    graph = runtime["graph"]
    width = runtime["model"].hid_dim
    flow, velocity = runtime["FlowMatchingModel"], runtime["MLPFlowMatching"]
    seed_all(seed)
    joint = flow(velocity(2 * width, dim_t=512, cond_dim=None), 2 * width).cuda()
    with torch.random.fork_rng(devices=[graph.x.device]):
        hidden = flow(velocity(width, dim_t=512, cond_dim=None), width).cuda()
    hidden_api.project_initialization(joint, hidden, width)
    if state_sha(hidden) != expected:
        raise ValueError("Hidden initialization disagrees with archived baseline")
    return hidden


def fit(runtime, target, values, baseline_build, args, key, hidden_api, state_sha, parent, deadline):
    from train_free_aux import auxiliary_sampler
    from training_trace import trace_training

    model, graph, detector = (runtime[k] for k in ("model", "graph", "detector"))
    initial = parent["arms"]["hidden"]["initial_state_sha256"]
    model.dm = initialize(runtime, args.seed, hidden_api, state_sha, initial)

    def build(x, edges):
        _, h, _ = baseline_build(x, edges)
        return values, h, None

    def normalize(inputs):
        if inputs is not values:
            raise ValueError("Training normalized an unregistered residual target")
        return target, None, None

    counts_aux = dict(auxiliary_calls_entered=0, auxiliary_calls_returned=0,
                      auxiliary_full_graph_sampler_steps_returned=0)
    directory = args.output / key
    directory.mkdir()
    with patch.object(model, "_build_z", build), patch.object(model, "_normalize_clip_with_stats", normalize):
        with auxiliary_sampler(detector, model.dm.velocity_fn, "noise_aux_elided", counts_aux):
            with trace_training(detector, directory, "free", initial, deadline) as counts:
                model._train_dm_free(graph, str(directory))
    if counts["optimizer_steps"] != counts_aux["auxiliary_calls_returned"]:
        raise ValueError("Unexpected auxiliary optimization count")
    events = [json.loads(line) for line in (directory / "free_trace.jsonl").read_text().splitlines()]
    selected = [e for e in events if e["kind"] == "selected_checkpoint"][-1]
    checkpoint = directory / "dm_self.pt"
    helper = archive_helper(args.archive_helper)
    if helper.digest(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Invalid learned flow checkpoint")
    model.dm.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    if state_sha(model.ae) != parent["ae_state_sha256"]:
        raise ValueError("Shared encoder changed during flow training")
    baseline_events = (args.pair_run / "hidden/free_trace.jsonl").read_text().splitlines()
    def trace(records):
        return [(event["rng_before"]["torch_cuda"], event["rng_after"]["torch_cuda"])
                for event in records if event["kind"] == "loss"]
    original_rng, target_rng = trace(map(json.loads, baseline_events)), trace(events)
    overlap = min(len(original_rng), len(target_rng))
    if not overlap or (original_rng[:overlap] != target_rng[:overlap]
                       and parent["environment"]["torch"] == str(torch.__version__)
                       and parent["environment"]["gpu"] == torch.cuda.get_device_name()):
        raise ValueError("Flow training random streams disagree on the originally registered stack")
    scores = sample(runtime, model.dm, target)
    info = dict(**counts, selected_epoch=selected["epoch"], checkpoint_sha256=selected["checkpoint_sha256"],
                initial_state_sha256=initial, final_state_sha256=state_sha(model.dm),
                overlapping_rng_epochs=overlap, rng_hashes_equal=original_rng[:overlap] == target_rng[:overlap])
    return scores, info


def main():
    args = arguments()
    archive = archive_helper(args.archive_helper)
    deadline = time.time() + args.wall_seconds
    runtime, parent, input_sha, config_sha = setup(args, archive, deadline)
    from ae_reconstruction import state_sha
    import train_hidden_free as hidden_api
    import spectral_view

    model, graph = (runtime[k] for k in ("model", "graph"))
    baseline_target, mean, scale = hidden_api.hidden_target(runtime, {}, {})
    baseline_build = model._build_z
    _, h, _ = baseline_build(graph.x, graph.edge_index)
    flow, velocity = runtime["FlowMatchingModel"], runtime["MLPFlowMatching"]
    baseline_flow = flow(velocity(model.hid_dim, dim_t=512, cond_dim=None), model.hid_dim).cuda()
    state = torch.load(args.pair_run / "hidden/dm_self.pt", map_location="cpu", weights_only=True)["state_dict"]
    baseline_flow.load_state_dict(state)
    baseline_quantile = sample(runtime, baseline_flow, baseline_target)
    latent = baseline_quantile.double() * scale + mean
    del baseline_flow, state, baseline_quantile
    arrays, results, fits = {}, {}, {}
    readout(runtime, latent, "base", results, arrays)
    center = baseline_target.double().mean(dim=0, keepdim=True) * scale + mean
    readout(runtime, center.expand_as(h), "centroid", results, arrays)
    with np.load(args.pair_run / "scores.npz", allow_pickle=False) as saved:
        baseline_archive = saved["hidden"]
    if not np.isfinite(baseline_archive).all() or baseline_archive.shape != (len(h),):
        raise ValueError("Invalid archived baseline score")
    difference = np.abs(baseline_archive.astype(np.float64) - arrays["base"])
    baseline_diff = dict(array_equal=bool(np.array_equal(baseline_archive, arrays["base"])),
                         changed_scores=int(np.count_nonzero(difference)),
                         max_abs_difference=float(difference.max()))
    with torch.no_grad():
        contexts = spectral_view.graph_context(h, graph.edge_index, x=graph.x)
    if args.shuffle_control:
        generator = torch.Generator(device=h.device).manual_seed(73011)
        shuffled = torch.randperm(len(h), device=h.device, generator=generator)
    for key, context, strength in args.variants:
        if time.time() >= deadline:
            raise TimeoutError("Experiment exceeded wall-time limit")
        with torch.no_grad():
            offset = contexts[context].double() * strength
            if offset.shape != h.shape or not torch.isfinite(offset).all():
                raise ValueError("Context has invalid shape or entries")
            values = h.double() - offset
            target, center_t, spread_t = standardized(values)
            exact_center = target.double().mean(dim=0, keepdim=True) * spread_t + center_t
        print("VARIANT", key, flush=True)
        if args.mode == "train":
            generated, fits[key] = fit(runtime, target, values, baseline_build, args, key, hidden_api,
                                       state_sha, parent, deadline)
            lifted = generated.double() * spread_t + center_t + offset
        else:
            lifted = latent + offset
        readout(runtime, lifted, key, results, arrays)
        readout(runtime, exact_center + offset, key + "_centroid", results, arrays)
        if args.shuffle_control:
            readout(runtime, latent + offset[shuffled], key + "_shuffled", results, arrays)
    score_path = args.output / "scores.npz"
    np.savez_compressed(score_path, **arrays)
    receipt = dict(status="complete", labels_read=False, mode=args.mode, dataset=args.dataset, seed=args.seed,
                   nodes=len(h), commit=archive.COMMIT, detector_manifest_sha256=archive.MANIFEST_SHA,
                   runner_sha256=archive.digest(__file__), context_sha256=archive.digest(spectral_view.__file__),
                   protocol_sha256=archive.digest(ROOT / "protocol.json"),
                   input_file_sha256=input_sha, config_sha256=config_sha, ae_state_sha256=parent["ae_state_sha256"],
                   baseline_receipt_sha256=archive.digest(args.pair_run / "receipt.json"), baseline_diff=baseline_diff,
                   baseline_checkpoint_sha256=parent["arms"]["hidden"]["checkpoint_sha256"],
                   sampling_seed=SAMPLE_SEED, euler_steps=runtime["cfg"]["inference"]["sample_steps"],
                   variants=[dict(key=key, context=context, strength=strength)
                             for key, context, strength in args.variants],
                   training=fits, results=results, scores_sha256=archive.digest(score_path),
                   environment=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                    gpu=torch.cuda.get_device_name()))
    temporary = args.output / "receipt.tmp"
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.output / "receipt.json")
    print("COMPLETE", args.dataset, args.seed, flush=True)


if __name__ == "__main__":
    main()
