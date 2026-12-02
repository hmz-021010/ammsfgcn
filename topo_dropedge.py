import torch


def dropedge_sparse_adj(adj, p=0.0, seed=None, renorm=True, preserve_self_loop=True, training=True):
    """Training-only DropEdge for a row-normalized sparse topology adjacency.

    The input adjacency is not modified. Non-self-loop undirected edge pairs are
    sampled together when both directions are present, self-loops are preserved
    by default, and row sums are re-normalized after edge removal.
    """
    if not training or p <= 0.0:
        return adj
    if p >= 1.0:
        raise ValueError("topology DropEdge p must be in [0, 1)")
    if not adj.is_sparse:
        raise ValueError("topology DropEdge expects a sparse tensor")

    adj = adj.coalesce()
    indices = adj.indices()
    values = adj.values()
    row = indices[0]
    col = indices[1]
    is_self_loop = row == col
    keep = torch.ones(values.size(0), dtype=torch.bool, device=values.device)

    non_self = ~is_self_loop
    if non_self.any():
        row_ns = row[non_self]
        col_ns = col[non_self]
        n = adj.size(0)
        lo = torch.minimum(row_ns, col_ns)
        hi = torch.maximum(row_ns, col_ns)
        pair_key = lo * n + hi
        unique_key, inverse = torch.unique(pair_key, sorted=False, return_inverse=True)
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(int(seed))
        pair_rand = torch.rand(unique_key.size(0), generator=generator).to(values.device)
        pair_keep = pair_rand >= p
        keep_non_self = pair_keep[inverse]
        keep[non_self] = keep_non_self

    if preserve_self_loop:
        keep[is_self_loop] = True
    kept_indices = indices[:, keep]
    kept_values = values[keep]

    if renorm:
        row_sum = torch.zeros(adj.size(0), dtype=kept_values.dtype, device=kept_values.device)
        row_sum.scatter_add_(0, kept_indices[0], kept_values)
        kept_values = kept_values / row_sum[kept_indices[0]].clamp_min(1e-12)

    return torch.sparse_coo_tensor(kept_indices, kept_values, adj.shape, device=adj.device).coalesce()
