"""Section 4.1: unchanged training-free streaming multi-hop encoder."""
import torch


@torch.no_grad()
def embedding_stream(adj, attrs, hops, device):
    """Existing streaming-encoder algebra, bounded memory, one hop at a time."""
    requested = set(hops)
    base = torch.as_tensor(attrs, dtype=torch.float32, device=device)
    adjacency = adj.to(device)
    current = base
    sum_h = torch.zeros_like(base)
    weighted_h = torch.zeros_like(base)
    weight_sum = torch.zeros((base.shape[0],1), dtype=base.dtype, device=device)
    norm = base.norm(2,1).add(1e-10)
    one = None
    for hop in range(1, max(requested)+1):
        current = torch.spmm(adjacency, current)
        if hop == 1:
            one = current.clone()
        sum_h += current
        affinity = (current*base).sum(1)/(current.norm(2,1).add(1e-10)*norm)
        weight = affinity.exp().unsqueeze(1)
        weighted_h += weight*current
        weight_sum += weight
        if hop in requested:
            z = base.clone() if hop == 1 else (sum_h-weighted_h/weight_sum+base)/hop
            yield hop, base, one, z

