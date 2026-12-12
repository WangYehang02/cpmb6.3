"""Screen or train high-pass coordinates recovered from the frozen encoder.

This launcher leaves the original research runner intact. It replaces only
the function constructing the frozen node origins and records its own hash
and numeric diagnostics alongside the original score receipt.
"""

import json
from pathlib import Path
from unittest.mock import patch

import torch

import screen_input
import spectral_view


DEFAULT_VARIANTS = (
    "preprop_uniform:0.25", "preprop_uniform:0.5",
    "preprop_reliable:0.25", "preprop_reliable:0.5",
    "egoonly_uniform:0.25", "egoonly_reliable:0.25",
    "postprop_uniform:0.25", "postprop_reliable:0.25",
)
MODE_NAMES = {
    f"{source}_{context}"
    for source in ("preprop", "egoonly", "postprop")
    for context in ("uniform", "reliable")
}


def bounded_origin(innovation, hidden_sd):
    """Center -innovation and enforce per-coordinate RMS and max budgets."""
    scale = hidden_sd.clamp_min(torch.finfo(innovation.dtype).tiny)
    limited = (-innovation / scale).clamp(-3, 3)
    limited = spectral_view._center(limited)
    rms = torch.linalg.vector_norm(limited, dim=0) / len(limited) ** 0.5
    maximum = limited.abs().amax(dim=0)
    penalty = torch.maximum(rms, maximum / 3).clamp_min(1)
    return (limited / penalty) * hidden_sd


@torch.no_grad()
def highpass_contexts(h, ego, edge_index, x, requested):
    """Compute the no-propagation, propagation-gap and post-propagation controls."""
    if ego.shape != h.shape or not torch.isfinite(ego).all():
        raise ValueError("The self-only view must have the same finite latent coordinates as H")
    src, dst = spectral_view._neighbors(edge_index, len(h), h.device)
    if not src.numel():
        return {mode: torch.zeros_like(h) for mode in requested}
    degree = torch.bincount(dst, minlength=len(h)).to(dtype=h.dtype)
    active = (degree > 0)[:, None]
    need_robust = any(mode.endswith("_reliable") for mode in requested)
    if need_robust:
        features = spectral_view._metric_features(x)
        weights, mass, reliability = spectral_view._peer_statistics(features, src, dst, degree)
        del features
    signals = {"preprop": ego - h, "egoonly": ego, "postprop": h}
    hs = torch.linalg.vector_norm(spectral_view._center(h), dim=0) / len(h) ** 0.5
    outputs = {}
    for mode in sorted(requested):
        source, context = mode.split("_")
        latent = spectral_view._center(signals[source])
        if context == "uniform":
            reference = spectral_view._aggregate(latent, src, dst)
            reference = reference / degree.clamp_min(1)[:, None]
            innovation = active * (latent - reference)
        else:
            reference = spectral_view._aggregate(latent, src, dst, weights)
            reference = reference / mass.clamp_min(1e-12)[:, None]
            innovation = reliability[:, None] * (latent - reference)
        outputs[mode] = bounded_origin(innovation, hs)
    return outputs


def read_args():
    with patch.object(screen_input, "DEFAULT_VARIANTS", DEFAULT_VARIANTS):
        args = screen_input.arguments()
    for _, mode, strength in args.variants:
        if mode not in MODE_NAMES or not 0 < strength <= 1:
            raise ValueError("Pre-propagation variants require a registered mode and strength in (0,1]")
    return args


def main():
    args = read_args()
    requested = {variant[1] for variant in args.variants}
    original_setup = screen_input.setup
    runtime = None
    diagnostics = {}

    def capture_runtime(*setup_args):
        nonlocal runtime
        setup = original_setup(*setup_args)
        runtime = setup[0]
        return setup

    @torch.no_grad()
    def graph_context(h, edge_index, x):
        model = runtime["model"]
        if model.ae.training:
            raise ValueError("Expected the frozen encoder in evaluation mode")
        nodes = torch.arange(len(h), dtype=edge_index.dtype, device=edge_index.device)
        self_only = torch.stack((nodes, nodes))
        # Each GCN layer sees unit-normalized identity adjacency.
        # Reading shared_encoder directly preserves GraphAE.emb.
        ego = model.ae.shared_encoder(x, self_only)
        contexts = highpass_contexts(h, ego, edge_index, x, requested)
        diagnostics["self_only_edges"] = len(h)
        diagnostics["ego_to_h_rms"] = (torch.linalg.vector_norm(ego - h) / h.numel() ** 0.5).item()
        hs = torch.linalg.vector_norm(spectral_view._center(h), dim=0) / len(h) ** 0.5
        hs = hs.clamp_min(torch.finfo(h.dtype).tiny)
        diagnostics["origins"] = {}
        for name, values in contexts.items():
            scaled = values / hs
            rms = (torch.linalg.vector_norm(scaled, dim=0) / len(h) ** 0.5).amax().item()
            maximum = scaled.abs().amax().item()
            if not torch.isfinite(values).all() or rms > 1.0001 or maximum > 3.0001:
                raise ValueError("An origin exceeded its bound")
            diagnostics["origins"][name] = {"max_feature_rms": rms, "max_feature_abs": maximum}
        return contexts

    with patch.object(screen_input, "setup", capture_runtime), \
         patch.object(screen_input, "arguments", lambda: args), \
         patch.object(spectral_view, "graph_context", graph_context):
        screen_input.main()
    path = args.output / "receipt.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt["preprop_runner_sha256"] = screen_input.archive_helper(args.archive_helper).digest(Path(__file__))
    receipt["prepropagation"] = diagnostics
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    main()
