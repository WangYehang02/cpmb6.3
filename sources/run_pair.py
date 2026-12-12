"""Train fresh H-only and H+R unconditional flows with the frozen release detector."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


COMMIT = "8c50f6a074c8e8146aeb0c62729f0c748a6bdcfc"
MANIFEST_SHA = "3920650632c217a2f99439be1600f12c8853c3d1c424c170b412ea2dfb1bd5c7"


def digest(path):
    check = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            check.update(block)
    return check.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def ae_loader(args, cfg):
    from ae_reconstruction import state_sha
    parent = read(args.checkpoint / "receipt.json")
    verify(parent["dataset"] == args.dataset and parent["seed"] == args.seed and
           parent["labels_read"] is False and parent["status"] == "complete", "Wrong source AE group")
    historical = args.historical_ae or (args.checkpoint / "historical_ae")
    if historical.is_dir():
        expected = parent["fixed_group"]["parent_selected_ae_sha256"]
        matches = [p for p in historical.glob("*.pt") if digest(p) == expected]
        verify(len(matches) == 1, "Historical AE file identity mismatch")
        selected = matches[0]
    else:
        expected = parent["ae_checkpoint_sha256"]
        info = read(args.checkpoint / "ae_record.json")
        selected = args.checkpoint / "ae_checkpoints" / (str(info["selected_epoch"]) + ".pt")
        if not selected.is_file():
            selected = selected.with_name("selected.pt")
    verify(digest(selected) == expected, "AE file digest mismatch")

    def load(model, graph, output, **unused):
        model.ae.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True)["state_dict"])
        actual = state_sha(model.ae)
        verify(actual == parent["ae_state_sha256"], "AE tensor-state mismatch")
        return dict(selected_state_sha256=actual, selected_checkpoint_sha256=expected,
                    parent_receipt_sha256=digest(args.checkpoint / "receipt.json"))
    return load


@contextmanager
def coupled_joint_noise(shape, seed, device):
    """Draw H exactly as in the unchanged OFF trainer; draw R on a separate generator."""
    default_draw = torch.randn_like
    independent = torch.Generator(device=device).manual_seed(82017000 + seed)
    counts = {"draws": 0}

    def draw(x, *args, **kwargs):
        verify(tuple(x.shape) == shape and not args and not kwargs, "Unexpected training draw")
        n, twice_width = shape
        half = x.new_empty(n, twice_width // 2)
        h = default_draw(half)
        r = torch.randn(half.shape, dtype=half.dtype, device=device, generator=independent)
        counts["draws"] += 1
        return torch.cat((h, r), dim=1)

    with patch.object(torch, "randn_like", draw):
        yield counts


@torch.no_grad()
def score_joint(runtime, target, mean, scale):
    model = runtime["model"]
    model.dm.eval()
    width = model.hid_dim
    generator = torch.Generator(device=target.device).manual_seed(1729)
    noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
    steps = runtime["cfg"]["inference"]["sample_steps"]
    sampled = runtime["detector"].sample_flow_matching(model.dm.velocity_fn, noise, num_steps=steps)
    verify(torch.isfinite(sampled).all().item(), "Nonfinite joint output")
    latent = (sampled[:, :width].double() * scale + mean).to(sampled.dtype).contiguous()
    graph = runtime["graph"]
    raw = runtime["decode"](latent)
    raw = runtime["smooth"](raw, graph.edge_index, runtime["cfg"]["inference"]["score_smoothing_alpha"],
                            raw.device).cpu().numpy()
    score, head = runtime["geometry_score"](raw, runtime["geometry"])
    return raw, score, dict(noise_seed=1729, sampler_steps=steps, geometry_diagnostics=head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    for name in ("detector", "inputs", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("checkpoint", "historical-ae", "geometry-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--wall-seconds", type=int, default=14400)
    args = parser.parse_args()
    deadline = time.time() + args.wall_seconds
    root = args.detector.resolve()
    sys.path[:0] = [str(root), str(root / "method"), str(root / "followup")]
    import run as release
    import ae_reconstruction
    import train_hidden_free as hidden_api
    from historical_runtime import seed_all
    from train_free_aux import auxiliary_sampler
    from training_trace import trace_training

    manifest_path = root / "bundle_manifest.json"
    verify(digest(manifest_path) == MANIFEST_SHA, "Detector manifest differs from pinned commit")
    manifest = read(manifest_path)
    release.file_sha256 = digest   # Streaming equivalent on Python < 3.11.
    for file, sha in manifest["files"].items():
        release.checked_file(root, file, sha)
    registration = manifest["graphs"][args.dataset]
    cfg_path = root / "configs" / (args.dataset + ".json")
    cfg = read(cfg_path)
    verify(args.seed in manifest["seeds"] and cfg["dataset"] == args.dataset, "Unregistered input")
    x, edge, input_file_sha, verification = release.verify_input(
        args.inputs / (args.dataset + ".npz"), registration)
    geometry = release.load_geometry(args.geometry_dir, args.dataset, registration) if args.geometry_dir else None
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["FMGAD_REUSE_CHECKPOINTS"] = "0"
    loader = patch.object(ae_reconstruction, "train_new_ae", ae_loader(args, cfg)) if args.checkpoint else nullcontext()
    with loader:
        rt = release.construct(args.seed, cfg, x, edge, geometry, root / "backbone", args.output, deadline)
    del x, edge
    model, graph, detector = rt["model"], rt["graph"], rt["detector"]
    original_cache = hidden_api.install_cache
    captured = {}

    def capture(*values):
        result = original_cache(*values)
        captured.update(target=result[0], build=model._build_z, normalize=model._normalize_clip_with_stats)
        return result

    with patch.object(hidden_api, "install_cache", capture):
        normed, mean, scale = hidden_api.hidden_target(rt, {}, {})
    width = model.hid_dim
    verify(torch.equal(normed, captured["target"][:, :width]), "Shared H targets differ")
    Flow, Velocity = rt["FlowMatchingModel"], rt["MLPFlowMatching"]
    seed_all(args.seed)
    joint = Flow(Velocity(2 * width, dim_t=512, cond_dim=None), 2 * width).cuda()
    with torch.random.fork_rng(devices=[graph.x.device]):
        hidden = Flow(Velocity(width, dim_t=512, cond_dim=None), width).cuda()
    hidden_api.project_initialization(joint, hidden, width)
    cpu_start, gpu_start = torch.get_rng_state(), torch.cuda.get_rng_state()
    ae_sha = ae_reconstruction.state_sha(model.ae)
    gate_sha = ae_reconstruction.state_sha(model.gate_module)
    verify(ae_sha == rt["ae_record"]["selected_state_sha256"], "Unexpected AE")
    arms, arrays, traces = {}, {}, {}
    for arm in ("hidden", "joint"):
        model.dm = hidden if arm == "hidden" else joint
        if arm == "joint":
            model._build_z, model._normalize_clip_with_stats = captured["build"], captured["normalize"]
        target = normed if arm == "hidden" else captured["target"]
        work = args.output / arm
        work.mkdir()
        initial = ae_reconstruction.state_sha(model.dm)
        counts_aux = dict(auxiliary_calls_entered=0, auxiliary_calls_returned=0,
                          auxiliary_full_graph_sampler_steps_returned=0)
        torch.set_rng_state(cpu_start)
        torch.cuda.set_rng_state(gpu_start)
        coupling = coupled_joint_noise(tuple(target.shape), args.seed, target.device) if arm == "joint" else nullcontext()
        started = time.monotonic()
        with coupling as noise, auxiliary_sampler(detector, model.dm.velocity_fn, "noise_aux_elided", counts_aux):
            with trace_training(detector, work, "free", initial, deadline) as counts:
                model._train_dm_free(graph, str(work))
        verify(counts["optimizer_steps"] == counts_aux["auxiliary_calls_returned"], "Incomplete optimization")
        if noise is not None:
            verify(noise["draws"] == 2 * counts["optimizer_steps"], "Unexpected coupled draw count")
        checkpoint = work / "dm_self.pt"
        model.dm.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
        scorer = hidden_api.score_hidden if arm == "hidden" else score_joint
        raw, score, scoring = scorer(rt, target, mean, scale)
        verify(all(a.shape == (len(target),) and np.isfinite(a).all() for a in (raw, score)), "Invalid score vector")
        arrays.update({arm: score, arm + "_raw": raw})
        events = [json.loads(line) for line in (work / "free_trace.jsonl").read_text().splitlines()]
        selected = [event for event in events if event["kind"] == "selected_checkpoint"][-1]
        traces[arm] = [(e["rng_before"]["torch_cuda"], e["rng_after"]["torch_cuda"]) for e in events if e["kind"] == "loss"]
        arms[arm] = dict(**counts, selected_epoch=selected["epoch"], loss_at_selection=selected["loss"],
                         initial_state_sha256=initial, final_state_sha256=ae_reconstruction.state_sha(model.dm),
                         checkpoint_sha256=digest(checkpoint), scoring=scoring, seconds=time.monotonic()-started)
        verify(digest(checkpoint) == selected["checkpoint_sha256"], "Selected flow checkpoint mismatch")
        verify(ae_reconstruction.state_sha(model.ae) == ae_sha and
               ae_reconstruction.state_sha(model.gate_module) == gate_sha, "Fixed AE/gate changed")
    overlap = min(len(v) for v in traces.values())
    verify(overlap > 0 and traces["hidden"][:overlap] == traces["joint"][:overlap], "Paired RNG streams disagree")
    score_path = args.output / "scores.npz"
    np.savez_compressed(score_path, **arrays)
    receipt = dict(status="complete", labels_read=False, dataset=args.dataset, seed=args.seed,
                   nodes=registration["nodes"], commit=COMMIT, detector_manifest_sha256=MANIFEST_SHA,
                   runner_sha256=digest(__file__), input_sha256=registration["input_sha256"],
                   input_file_sha256=input_file_sha, input_verification=verification, config_sha256=digest(cfg_path),
                   geometry_source="frozen_external" if geometry is not None else "recomputed_from_graph",
                   ae_source="authenticated_archive" if args.checkpoint else "fresh",
                   ae_state_sha256=ae_sha, gate_state_sha256=gate_sha, ae_record=rt["ae_record"],
                   paired_rng_epochs_verified=overlap, paired_sampling_seed=1729,
                   new_flow_fits=2, scores_sha256=digest(score_path), arms=arms,
                   environment=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                    gpu=torch.cuda.get_device_name(), host=platform.node()))
    tmp = args.output / "receipt.tmp"
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(args.output / "receipt.json")
    print("COMPLETE", args.dataset, args.seed, flush=True)


if __name__ == "__main__":
    main()
