"""Single-branch anomaly scoring from attribute-similarity anchor attention.

No local branch or labels enter this module. Both anchor classes use the
same softmax rule, normalized independently within each full anchor set.
"""

import math

import torch
import torch.nn.functional as F


METRICS = ("euclidean", "cosine", "manhattan")


def _validate_inputs(embedding, affinity_features, normal_indices,
                     anomaly_indices, temperatures, chunk_size):
    for name, matrix in (("embedding", embedding),
                         ("affinity_features", affinity_features)):
        if (not isinstance(matrix, torch.Tensor) or matrix.ndim != 2
                or not matrix.is_floating_point() or matrix.shape[1] == 0):
            raise ValueError(f"{name} must be a floating-point matrix with nonempty features")
        if not bool(torch.isfinite(matrix).all()):
            raise ValueError(f"{name} must contain only finite values")
    if affinity_features.shape[0] != embedding.shape[0]:
        raise ValueError("embedding and affinity_features must have the same number of rows")
    if affinity_features.device != embedding.device:
        raise ValueError("embedding and affinity_features must be on the same device")
    if (isinstance(chunk_size, bool) or not isinstance(chunk_size, int)
            or not 1 <= chunk_size <= 4096):
        raise ValueError("chunk_size must be an integer in 1..4096")
    try:
        supplied = tuple(temperatures)
    except TypeError as error:
        raise ValueError("temperatures must be a nonempty iterable") from error
    if not supplied:
        raise ValueError("temperatures must be nonempty")
    parsed = []
    for temperature in supplied:
        try:
            value = float(temperature)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("each temperature must be positive or positive infinity") from error
        if isinstance(temperature, bool) or math.isnan(value) or value <= 0:
            raise ValueError("each temperature must be positive or positive infinity")
        if value in parsed:
            raise ValueError("temperatures must be unique")
        parsed.append(value)
    anchor_sets = []
    for name, indices in (("normal_indices", normal_indices),
                          ("anomaly_indices", anomaly_indices)):
        if (not isinstance(indices, torch.Tensor) or indices.ndim != 1
                or indices.dtype != torch.long):
            raise ValueError(f"{name} must be a one-dimensional torch.long tensor")
        if indices.numel() < 1:
            raise ValueError("each class must contain at least one anchor")
        if bool(((indices < 0) | (indices >= embedding.shape[0])).any()):
            raise ValueError(f"{name} contains an out-of-range index")
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError("anchor indices must be unique within each class")
        anchor_sets.append(indices.to(device=embedding.device))
    combined = torch.cat(anchor_sets)
    if torch.unique(combined).numel() != combined.numel():
        raise ValueError("normal and anomaly anchor classes must be disjoint")
    return tuple(anchor_sets), tuple(parsed)


def _weights(similarity, temperature):
    """Stable softmax of attribute cosine similarity, including tau=infinity."""
    dtype = similarity.dtype
    if math.isinf(temperature):
        return torch.full_like(similarity, 1 / similarity.shape[1])
    if temperature < torch.finfo(dtype).tiny or temperature > torch.finfo(dtype).max:
        similarity = similarity.double()
    shifted = (similarity - similarity.max(1, keepdim=True).values) / temperature
    return torch.softmax(shifted, dim=1).to(dtype=dtype)


def _weight_summary(max_weights, anchor_count):
    values = max_weights.double()
    return {
        "max_weight_mean": float(values.mean()),
        "max_weight_median": float(torch.quantile(values, 0.5)),
        "gain_mean": float((values * anchor_count).mean()),
        "gain_median": float(torch.quantile(values * anchor_count, 0.5)),
    }


@torch.no_grad()
def single_branch_profiles(embedding, affinity_features, normal_indices,
                           anomaly_indices, temperatures, chunk_size=512):
    """Return ``(profiles, metadata)`` for three weighted embedding distances.

    ``profiles[metric][tau] = (G_N, G_A)`` contains length-N vectors with
    the embedding dtype/device. The only weights are
    ``w_ij = exp(cos(f_i,f_j)/tau) / sum_j exp(cos(f_i,f_j)/tau)``.
    Each class uses its full anchor set, including the query itself when it
    is a class anchor. ``f`` and ``z`` may have different feature dimensions.

    Euclidean and Manhattan distances use unnormalized embeddings; cosine
    distance is ``1-cos(z_i,z_j)``. Zero-vector cosine is defined as zero,
    matching torch normalization/cosine conventions. Temperature infinity
    gives the uniform control. No N-by-N pairwise matrix is constructed.

    Metadata is JSON-ready with string temperature keys, including "inf";
    it summarizes max anchor weight and ``K*max_weight`` for each class.
    Half/bfloat16 computation uses float32 and preserves the output dtype.
    """
    anchor_sets, temperatures = _validate_inputs(
        embedding, affinity_features, normal_indices, anomaly_indices,
        temperatures, chunk_size)
    count = embedding.shape[0]
    work_dtype = (torch.float64 if embedding.dtype == torch.float64
                  or affinity_features.dtype == torch.float64 else torch.float32)
    z = embedding.to(dtype=work_dtype)
    f = affinity_features.to(dtype=work_dtype)
    z_unit = F.normalize(z, dim=1, eps=1e-12)
    f_unit = F.normalize(f, dim=1, eps=1e-12)
    z_anchors = tuple(z[indices] for indices in anchor_sets)
    z_unit_anchors = tuple(z_unit[indices] for indices in anchor_sets)
    f_unit_anchors = tuple(f_unit[indices] for indices in anchor_sets)
    profiles = {
        metric: {
            temperature: (embedding.new_empty(count), embedding.new_empty(count))
            for temperature in temperatures
        }
        for metric in METRICS
    }
    maxima = {
        temperature: (z.new_empty(count), z.new_empty(count))
        for temperature in temperatures
    }
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        for class_index, indices in enumerate(anchor_sets):
            affinity = (f_unit[start:stop] @ f_unit_anchors[class_index].T).clamp(-1, 1)
            distances = {
                "euclidean": torch.cdist(
                    z[start:stop], z_anchors[class_index], p=2,
                    compute_mode="donot_use_mm_for_euclid_dist"),
                "cosine": (1 - z_unit[start:stop] @ z_unit_anchors[class_index].T).clamp(0, 2),
                "manhattan": torch.cdist(z[start:stop], z_anchors[class_index], p=1),
            }
            if any(not bool(torch.isfinite(value).all()) for value in distances.values()):
                raise ValueError("distance overflowed; rescale finite embedding values")
            for temperature in temperatures:
                weights = _weights(affinity, temperature)
                maxima[temperature][class_index][start:stop] = weights.max(1).values
                for metric, distance in distances.items():
                    profiles[metric][temperature][class_index][start:stop] = (
                        weights * distance).sum(1).to(embedding.dtype)
    metadata = {
        "temperatures": ["inf" if math.isinf(value) else value for value in temperatures],
        "normal_anchor_count": int(anchor_sets[0].numel()),
        "anomaly_anchor_count": int(anchor_sets[1].numel()),
        "affinity_feature_dimension": int(affinity_features.shape[1]),
        "embedding_dimension": int(embedding.shape[1]),
        "includes_self": True,
        "metrics": list(METRICS),
        "temperature_stats": {
            str(temperature): {
                name: _weight_summary(maxima[temperature][class_index], indices.numel())
                for class_index, (name, indices) in enumerate(zip(("normal", "anomaly"), anchor_sets))
            }
            for temperature in temperatures
        },
    }
    return profiles, metadata


def score_from_profiles(GN, GA, kind="difference", rho=1):
    """Contrast two nonnegative class distances without rank calibration.

    ``difference`` gives ``GN-rho*GA``; ``relative`` gives
    ``GN/(GN+GA)`` with the neutral value 0.5 when both sides are zero.
    Relative arithmetic uses a common per-node scale to avoid overflow,
    leaving the mathematical ratio unchanged. rho affects difference only.
    """
    if (not isinstance(GN, torch.Tensor) or not isinstance(GA, torch.Tensor)
            or GN.ndim != 1 or GA.ndim != 1 or GN.shape != GA.shape
            or not GN.is_floating_point() or not GA.is_floating_point()
            or GN.dtype != GA.dtype or GN.device != GA.device):
        raise ValueError("GN and GA must be equal-shaped floating vectors with the same dtype/device")
    if (not bool(torch.isfinite(GN).all()) or not bool(torch.isfinite(GA).all())
            or bool((GN < 0).any()) or bool((GA < 0).any())):
        raise ValueError("GN and GA must contain finite nonnegative distances")
    if kind not in ("difference", "relative"):
        raise ValueError("kind must be 'difference' or 'relative'")
    try:
        rho_value = float(rho)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("rho must be positive and finite") from error
    if isinstance(rho, bool) or not math.isfinite(rho_value) or rho_value <= 0:
        raise ValueError("rho must be positive and finite")
    if kind == "difference":
        return GN - rho_value * GA
    scale = torch.maximum(GN, GA)
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled_normal, scaled_anomaly = GN / safe_scale, GA / safe_scale
    denominator = scaled_normal + scaled_anomaly
    safe_denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return torch.where(scale > 0, scaled_normal / safe_denominator, torch.full_like(GN, .5))
