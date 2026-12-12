"""Fixed graph-conditioned origins for latent flow coordinates.

Each row is a node, and edges follow the PyG source/destination convention.
The coordinate transformation for a fixed origin B is Z = H - eta * B.
When decoding a sample, add exactly that same frozen eta * B, in the
original node order. The operation is invertible conditional on B. Even
though B is initially estimated from H (and optionally X), one must not
re-estimate it from a new latent sample.
"""

import torch


def _center(values):
    return values - values.mean(dim=0, keepdim=True)


def _neighbors(edge_index, size, device):
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape (2, edges)")
    edge_index = edge_index.to(device=device, dtype=torch.long)
    src, dst = edge_index
    # Canonical distinct pairs. Parallel edges are the same neighbor.
    ids = (dst * size).add_(src).unique(sorted=True)
    src = ids.remainder(size)
    dst = torch.div(ids, size, rounding_mode="floor")
    nonself = src != dst
    return src[nonself], dst[nonself]


def _edge_batches(src, dst, feature_width):
    # Bound gathered edge-feature elements for wide features or dense graphs.
    size = max(1, min(262144, 8388608 // feature_width))
    for start in range(0, src.numel(), size):
        end = start + size
        yield slice(start, end), src[start:end], dst[start:end]


def _aggregate(values, src, dst, weights=None):
    total = torch.zeros_like(values)
    for interval, sources, destinations in _edge_batches(src, dst, values.size(1)):
        rows = values[sources]
        if weights is not None:
            rows = rows * weights[interval, None]
        total.index_add_(0, destinations, rows)
    return total


def _metric_features(values):
    # Per-feature standardization defines a dimensionless dispersion, with a
    # graph-relative scale floor to cap essentially constant dimensions.
    centered = _center(values)
    scales = torch.linalg.vector_norm(centered, dim=0) / values.size(0) ** 0.5
    reference_scale = scales.square().mean().sqrt().clamp_min(1e-12)
    scale_floor = (0.1 * reference_scale).clamp_min(1e-12)
    return centered.div_(scales.clamp_min(scale_floor)).clamp_(-6, 6)


def _peer_statistics(values, src, dst, degree):
    support = degree.clamp_min(1)
    neighborhood = _aggregate(values, src, dst) / support[:, None]
    distance = values.new_empty(src.shape)
    for interval, sources, destinations in _edge_batches(src, dst, values.size(1)):
        distance[interval] = (values[sources] - neighborhood[destinations]).square().mean(dim=1)
    # Account for feature matrices that are partly or wholly constant, using
    # a floor of one half standardized unit for the soft robustness scale.
    graph_dispersion = (torch.linalg.vector_norm(values).square() / values.numel()).clamp_min(0.5)
    weighted_distance = distance / graph_dispersion
    weights = 1 / (1 + weighted_distance)
    mass = degree.new_zeros(degree.shape).index_add_(0, dst, weights)
    mass_squared = degree.new_zeros(degree.shape).index_add_(0, dst, weights.square())
    dispersion = degree.new_zeros(degree.shape).index_add_(0, dst, weights * weighted_distance)
    effective_support = mass.square() / mass_squared.clamp_min(1e-12)
    reliability = effective_support / (effective_support + 2)
    reliability = reliability / (1 + dispersion / mass.clamp_min(1e-12))
    return weights, mass, reliability


@torch.no_grad()
def graph_context(h, edge_index, x=None):
    """Return four centered, frozen coordinate-origin estimates of shape H.

    uniform uses the uniform incoming-neighbor mean, centered at the graph
    mean. reliable downweights peers far from the *neighbor-set* centroid
    in feature space (no affinity to the receiving node), and shrinks
    toward the graph mean using effective neighbor count and dispersion.
    x, when supplied, is the pre-propagation feature space for these
    reliability estimates. The reference vectors always have H's width.
    uniform_boost and boost have the opposite sign of the uniform and
    confidence-weighted high-pass innovations. Subtracting these origins
    amplifies the innovations. Isolates contribute zero before centering.
    """
    if h.ndim != 2 or not h.size(0) or not h.size(1) or not h.is_floating_point():
        raise ValueError("h must be a nonempty floating-point node matrix")
    if x is not None and (x.ndim != 2 or x.size(0) != h.size(0) or not x.size(1)):
        raise ValueError("x must have the same node population as h")
    names = ("uniform", "reliable", "uniform_boost", "boost")
    src, dst = _neighbors(edge_index, h.size(0), h.device)
    if not src.numel():
        return {name: torch.zeros_like(h) for name in names}

    dtype = h.dtype if h.dtype in (torch.float32, torch.float64) else torch.float32
    values = _center(h.to(dtype=dtype))
    degree = torch.bincount(dst, minlength=len(h)).to(dtype=dtype)
    active = degree.gt(0)[:, None]
    peer = _aggregate(values, src, dst) / degree.clamp_min(1)[:, None]
    feature = values if x is None else x.to(device=h.device, dtype=dtype)
    weights, mass, reliability = _peer_statistics(_metric_features(feature), src, dst, degree)
    robust_peer = _aggregate(values, src, dst, weights) / mass.clamp_min(1e-12)[:, None]
    reliability = reliability[:, None]
    contexts = (
        peer,
        reliability * robust_peer,
        active * (peer - values),
        reliability * (robust_peer - values),
    )
    return {name: _center(context).to(dtype=h.dtype) for name, context in zip(names, contexts)}
