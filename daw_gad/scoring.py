"""Efficient fixed-formula tools for single-branch hyperparameter searches.

Only original-embedding Euclidean distances and attribute-cosine attention
enter scoring. Query subsets restrict work to validation nodes without
changing the full-graph anchor sets. Ordered class prefixes reuse pairwise
distances across K and temperature candidates.
"""

import math
import numbers

import torch
import torch.nn.functional as F

from .scoring_base import (
    _validate_inputs, _weights, _weight_summary,
)


def _query_indices(query_indices, embedding):
    if query_indices is None:
        return torch.arange(embedding.shape[0], device=embedding.device)
    if (not isinstance(query_indices, torch.Tensor) or query_indices.ndim != 1
            or query_indices.dtype != torch.long or query_indices.numel() == 0):
        raise ValueError("query_indices must be a nonempty one-dimensional torch.long tensor")
    if bool(((query_indices < 0) | (query_indices >= embedding.shape[0])).any()):
        raise ValueError("query_indices contains an out-of-range index")
    return query_indices.to(device=embedding.device)


def _ks(ks, available):
    try:
        supplied = tuple(ks)
    except TypeError as error:
        raise ValueError("ks must be a nonempty iterable of positive integers") from error
    if not supplied:
        raise ValueError("ks must be nonempty")
    result = []
    for k in supplied:
        if isinstance(k, bool) or not isinstance(k, numbers.Integral) or not 1 <= k <= available:
            raise ValueError("each K must be an integer in 1..min(class anchor counts)")
        if int(k) in result:
            raise ValueError("ks must contain unique values")
        result.append(int(k))
    return tuple(result)


@torch.no_grad()
def _profiles(embedding, attrs, ordered_normal, ordered_anomaly, ks,
              temperatures, query_indices, chunk_size, with_weight_summary):
    anchors, temperatures = _validate_inputs(
        embedding, attrs, ordered_normal, ordered_anomaly, temperatures, chunk_size)
    ks = _ks(ks, min(indices.numel() for indices in anchors))
    queries = _query_indices(query_indices, embedding)
    query_count = queries.numel()
    max_k = max(ks)
    anchors = tuple(indices[:max_k] for indices in anchors)
    work_dtype = (torch.float64 if embedding.dtype == torch.float64
                  or attrs.dtype == torch.float64 else torch.float32)
    z = embedding.to(dtype=work_dtype)
    x_unit = F.normalize(attrs.to(dtype=work_dtype), dim=1, eps=1e-12)
    z_anchors = tuple(z[indices] for indices in anchors)
    x_anchors = tuple(x_unit[indices] for indices in anchors)
    profiles = {
        (k, tau): (embedding.new_empty(query_count), embedding.new_empty(query_count))
        for k in ks for tau in temperatures
    }
    maxima = ({
        (k, tau): (z.new_empty(query_count), z.new_empty(query_count))
        for k in ks for tau in temperatures
    } if with_weight_summary else None)
    for start in range(0, query_count, chunk_size):
        stop = min(start + chunk_size, query_count)
        query_chunk = queries[start:stop]
        z_query, x_query = z[query_chunk], x_unit[query_chunk]
        for class_index in range(2):
            # These two matrices are calculated once at max K for each
            # query chunk/class, independently of the number of candidates.
            distance = torch.cdist(
                z_query, z_anchors[class_index], p=2,
                compute_mode="donot_use_mm_for_euclid_dist")
            if not bool(torch.isfinite(distance).all()):
                raise ValueError("Euclidean distance overflowed; rescale embedding values")
            similarity = (x_query @ x_anchors[class_index].T).clamp(-1, 1)
            for k in ks:
                for tau in temperatures:
                    # Each prefix needs its own maximum shift. Shifting by
                    # the max-K maximum can underflow an entire small prefix.
                    weights = _weights(similarity[:, :k], tau)
                    profiles[k, tau][class_index][start:stop] = (
                        weights * distance[:, :k]).sum(1).to(embedding.dtype)
                    if maxima is not None:
                        maxima[k, tau][class_index][start:stop] = weights.max(1).values
    metadata = None
    if maxima is not None:
        metadata = {
            "temperatures": ["inf" if math.isinf(tau) else tau for tau in temperatures],
            "ks": list(ks),
            "full_graph_node_count": int(embedding.shape[0]),
            "query_count": int(query_count),
            "query_subset": query_indices is not None,
            "embedding_dimension": int(embedding.shape[1]),
            "affinity_feature_dimension": int(attrs.shape[1]),
            "includes_self": True,
            "distance": "unnormalized Euclidean distance in embedding z",
            "weight": "classwise softmax of attribute cosine similarity divided by tau",
            "prefix_stats": {
                str(k): {
                    str(tau): {
                        name: _weight_summary(maxima[k, tau][class_index], k)
                        for class_index, name in enumerate(("normal", "anomaly"))
                    }
                    for tau in temperatures
                }
                for k in ks
            },
        }
    return profiles, metadata


def euclidean_anchor_profiles(embedding, attrs, normal, anomaly, temperatures,
                              chunk_size=512, query_indices=None):
    """Return ``(profiles, metadata)`` for fixed equal-sized full anchor sets.

    ``profiles[tau]=(GN,GA)`` contains torch vectors with embedding dtype and
    device. Inputs remain whole-graph matrices; optional ``query_indices``
    selects which rows are evaluated and fixes output order, preserving all
    supplied class anchors including self. Classes must have equal size K.
    """
    if (not isinstance(normal, torch.Tensor) or not isinstance(anomaly, torch.Tensor)
            or normal.numel() != anomaly.numel()):
        raise ValueError("normal and anomaly must be equal-sized torch anchor tensors")
    k = normal.numel()
    prefixes, metadata = _profiles(
        embedding, attrs, normal, anomaly, (k,), temperatures,
        query_indices, chunk_size, True)
    profiles = {tau: values for (candidate_k, tau), values in prefixes.items()}
    metadata["normal_anchor_count"] = k
    metadata["anomaly_anchor_count"] = k
    metadata["temperature_stats"] = metadata["prefix_stats"].pop(str(k))
    del metadata["prefix_stats"]
    return profiles, metadata


def class_distance_prefixes(z, x, ordered_normal, ordered_anomaly, ks,
                            temperatures, query_indices=None, chunk_size=512):
    """Return ``{(K,tau):(GN,GA)}`` using caller-ordered anchor prefixes.

    No anchor sorting takes place here. For an ascending anchor statistic,
    callers should pass normal order[:maxK] and anomaly
    order[-maxK:].flip(0), so every anomaly prefix is exactly the high-end
    top K. Only max-K distances/similarities are computed. There are no
    labels, score formulas, local branches, or additional distance variants.
    """
    profiles, _ = _profiles(z, x, ordered_normal, ordered_anomaly, ks,
                            temperatures, query_indices, chunk_size, False)
    return profiles


def encode_prefix_states(states, L):
    """Encode propagation states 0..L without modifying their list/tensors.

    Uses the same operations and accumulation order as the original
    ``utils.Affinity_Gated_Residual_Encoder(states[:L+1])``. In particular,
    norm stabilizers are added after norms, and hop states are averaged
    after their separate residual gates. The returned tensor is newly
    computed, even when L=1, and gradients are preserved when requested.
    """
    if isinstance(L, bool) or not isinstance(L, numbers.Integral) or L < 1:
        raise ValueError("L must be a positive integer")
    if not isinstance(states, (list, tuple)) or len(states) < L + 1:
        raise ValueError("states must contain the raw state plus at least L propagated states")
    prefix = states[:int(L) + 1]
    first = prefix[0]
    if not isinstance(first, torch.Tensor) or first.ndim != 2 or not first.is_floating_point():
        raise ValueError("states must be floating-point matrices of the same shape")
    for state in prefix:
        if (not isinstance(state, torch.Tensor) or state.shape != first.shape
                or not state.is_floating_point() or not bool(torch.isfinite(state).all())):
            raise ValueError("states must be finite floating-point matrices of the same shape")
    base = first.to(first.device)
    norm_base = torch.norm(base, 2, 1).add(1e-10)
    affinities = []
    for state in prefix[1:]:
        hop = state.to(first.device)
        norm_hop = torch.norm(hop, 2, 1).add(1e-10)
        affinity = (hop * base).sum(1) / (norm_hop * norm_base)
        affinities.append(affinity.unsqueeze(1))
    attention = F.softmax(torch.cat(affinities, dim=1), dim=1)
    residuals = []
    for index, state in enumerate(prefix[1:]):
        hop = state.to(first.device)
        gate = attention[:, index].unsqueeze(1)
        residuals.append((1 - gate) * hop + gate * base)
    return sum(residuals) / int(L)
