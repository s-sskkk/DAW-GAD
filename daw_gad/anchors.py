"""Section 4.2: rank calibration and stable anchor ordering."""
import torch


def percentile_rank(values, valid_mask=None):
    # 对有效节点执行稳定排序，并用平均秩处理并列分数。
    """Return average-tie percentile ranks for the selected one-dimensional values."""
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if valid_mask is None:
        valid_mask = torch.ones_like(values, dtype=torch.bool)
    if valid_mask.shape != values.shape or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a boolean tensor shaped like values")

    original_device = values.device
    if values.is_cuda:
        values = values.cpu()
        valid_mask = valid_mask.cpu()
    candidate_indices = torch.nonzero(valid_mask, as_tuple=False).flatten()
    count = candidate_indices.numel()
    if count < 2:
        raise ValueError("at least two valid candidates are required")

    output_dtype = values.dtype if values.is_floating_point() else torch.get_default_dtype()
    result = torch.full(values.shape, float("nan"), device=values.device, dtype=output_dtype)
    sorted_indices = _stable_score_order(values, candidate_indices)
    sorted_values = values[sorted_indices]
    group_starts = torch.ones(count, device=values.device, dtype=torch.bool)
    group_starts[1:] = sorted_values[1:] != sorted_values[:-1]
    group_ids = group_starts.cumsum(dim=0) - 1
    _, group_counts = torch.unique_consecutive(group_ids, return_counts=True)
    group_ends = group_counts.cumsum(dim=0)
    group_begins = group_ends - group_counts
    average_ranks = (group_begins.to(output_dtype) + 1 + group_ends.to(output_dtype)) / 2
    ranks = (average_ranks - 1) / (count - 1)
    result[sorted_indices] = ranks[group_ids]
    return result.to(original_device)



def _stable_score_order(scores, candidate_indices):
    # 按分数稳定排序候选节点，确保并列结果可复现。
    original_device = candidate_indices.device
    if scores.is_cuda:
        scores = scores.cpu()
        candidate_indices = candidate_indices.cpu()
    order = torch.argsort(scores[candidate_indices], stable=True)
    return candidate_indices[order].to(original_device)



def _row_norm(rows):
    # 计算每个节点表示的二范数。
    return torch.linalg.vector_norm(rows, dim=1)



def _normalize_rows(rows):
    # 对节点表示逐行归一化，并避免零范数除法。
    norms = _row_norm(rows).unsqueeze(1)
    return rows / norms.clamp_min(torch.finfo(rows.dtype).eps)



def _cosine_by_row(left, right, chunk_size=4096):
    # 分块计算两组对齐节点表示之间的逐行余弦相似度。
    """Compute aligned row cosine similarities without full-size temporaries."""
    if not 1 <= chunk_size <= 4096:
        raise ValueError("chunk_size must be in 1..4096")
    chunks = []
    for start in range(0, left.shape[0], chunk_size):
        end = min(start + chunk_size, left.shape[0])
        chunks.append(
            (_normalize_rows(left[start:end])
             * _normalize_rows(right[start:end])).sum(dim=1)
        )
    if chunks:
        return torch.cat(chunks)
    return (_normalize_rows(left) * _normalize_rows(right)).sum(dim=1)



@torch.no_grad()
def weighted_rank_anchor_order(z, raw, attribute_score, lambda_weight):
    """Fuse multi-hop deviation rank and external attribute-evidence rank.

    consensus=lambda*R(1-cos(z,raw))+(1-lambda)*R(attribute_score).
    Uses the existing average-tie percentile ranks and stable node-index
    order. Zero-attribute rows are excluded even when lambda=1.
    """
    if (not isinstance(z, torch.Tensor) or not isinstance(raw, torch.Tensor)
            or z.ndim != 2 or raw.shape != z.shape or not z.is_floating_point()
            or not raw.is_floating_point() or raw.device != z.device
            or not bool(torch.isfinite(z).all()) or not bool(torch.isfinite(raw).all())):
        raise ValueError("z/raw must be finite floating-point matrices with matching shape/device")
    if (not isinstance(attribute_score, torch.Tensor) or attribute_score.ndim != 1
            or attribute_score.shape[0] != z.shape[0] or not attribute_score.is_floating_point()):
        raise ValueError("attribute_score must be a floating-point vector of graph length")
    try:
        lambda_weight = float(lambda_weight)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("lambda_weight must be in [0,1]") from error
    if not 0 <= lambda_weight <= 1:
        raise ValueError("lambda_weight must be in [0,1]")
    valid = _row_norm(raw) > 0
    attribute_score = attribute_score.to(device=z.device, dtype=z.dtype)
    if int(valid.sum()) < 2 or not bool(torch.isfinite(attribute_score[valid]).all()):
        raise ValueError("at least two valid nodes and finite evidence on all valid nodes are required")
    multi = 1 - _cosine_by_row(z, raw)
    consensus = (lambda_weight * percentile_rank(multi, valid)
                 + (1 - lambda_weight) * percentile_rank(attribute_score, valid))
    indices = torch.nonzero(valid, as_tuple=False).flatten()
    return _stable_score_order(consensus, indices)

