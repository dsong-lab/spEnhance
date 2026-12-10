import numpy as np
import torch
from scipy.spatial.distance import cdist

def build_grid_edge_index(height, width, k=4, self_loop=False, device=None, row_chunk=32):
    xy = np.array([[i, j] for i in range(height) for j in range(width)])
    n = len(xy)
    kk = min(k, n - 1)
    edges = np.empty((n * kk * 2 + (n if self_loop else 0), 2), dtype=np.int64)
    for start in range(0, n, row_chunk):
        distances = cdist(xy[start:start + row_chunk], xy)
        for local, row in enumerate(distances):
            src = start + local
            nearest = np.argsort(row)[1:k + 1]
            offset = src * kk * 2
            edges[offset:offset + kk * 2:2, 0] = src
            edges[offset:offset + kk * 2:2, 1] = nearest
            edges[offset + 1:offset + kk * 2:2, 0] = nearest
            edges[offset + 1:offset + kk * 2:2, 1] = src
    if self_loop:
        edges[-n:] = np.column_stack((np.arange(n), np.arange(n)))
    return torch.from_numpy(edges).t().contiguous().to(device=device)
from torch_geometric.nn import GCNConv

def inference_block(block, x, edges):
    if isinstance(block.conv, GCNConv) and (not block.training) and (x.shape[0] >= 2048):
        block.conv.decomposed_layers = 16
        residual = x
        result = torch.nn.functional.leaky_relu(block.conv(x, edges), negative_slope=0.1)
        if block.residual:
            return result + residual
        if hasattr(block, 'res_proj'):
            return result + block.res_proj(residual)
        return result
    return block(x, edges)
