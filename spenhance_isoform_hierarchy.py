import torch
from torch.nn import functional as F
from spenhance_model import spEnhance, build_grid_edge_index, batch_edge_index

def group_sum(x, parents, n):
    out = x.new_zeros((*x.shape[:-1], n))
    return out.scatter_add(-1, parents.expand_as(x), x)

class spEnhanceGeneBackbone(spEnhance):

    def __init__(self, lr, num_features, num_genes, ori_radius, scale, parent_index, gene_scale, graph_model='gcn', bias=False, gat_heads=1):
        super().__init__(lr, num_features, num_genes, ori_radius, bias, graph_model, gat_heads)
        if graph_model != 'gcn':
            raise ValueError('spEnhanceIsoform requires the GCN backbone')
        if len(scale) != sum(num_genes) or len(parent_index) != len(scale):
            raise ValueError('output mapping')
        pi = torch.tensor(parent_index, dtype=torch.long)
        if set(parent_index) != set(range(len(gene_scale))):
            raise ValueError('parent mapping')
        for name, values in [('count_scale', scale), ('gene_scale', gene_scale)]:
            t = torch.tensor(values, dtype=torch.float32)
            if not torch.isfinite(t).all() or (t <= 0).any():
                raise ValueError(name)
            self.register_buffer(name, t)
        self.register_buffer('parents', pi)
        self.register_buffer('sizes', torch.bincount(pi).float())
        self.save_hyperparameters()

    def spatial_latent(self, x, edge_index=None):
        batch, n, c = x.shape
        side = int(n ** 0.5)
        if edge_index is None:
            edge_index = self._cached(('edges', side, batch, str(self.device)), lambda: batch_edge_index(build_grid_edge_index(side, side), batch, n).to(self.device))
        z = x.float().reshape(batch * n, c).to(self.device)
        z = self.conv2(self.conv1(z, edge_index), edge_index)
        return z

    def from_latent(self, z):
        return torch.cat([h(z) for h in self.output], -1)

    def forward(self, x):
        z = self.spatial_latent(x)
        z = F.dropout(z, 0.5, training=self.training)
        return self.from_latent(z).reshape(x.shape[0], x.shape[1], -1)

    def on_before_optimizer_step(self, optimizer):
        norms = [p.grad.detach().norm() for p in self.parameters() if p.grad is not None]
        norm = torch.stack(norms).norm() if norms else self.count_scale.new_zeros(())
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient norm; refusing optimizer update')
        self.log('gradient_norm', norm, on_step=False, on_epoch=True, batch_size=1)

    def configure_optimizers(self):
        return torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.lr)
