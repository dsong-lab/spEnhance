import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from spenhance_multimodal_model import spEnhanceProteinMeta
from spenhance_rna_atac_losses import atac_objective, observation
import numpy as np
from spenhance_model import build_grid_edge_index, batch_edge_index

def initialize_atac_observation(self, lr, num_features, num_transcript_genes, num_atac_targets, ori_radius, atac_minimum, atac_scale, atac_loss='poisson_bce', theta=1.0, detection_weight=0.1, huber_beta=1.0, eps=1e-08, bias=False, graph_model='gcn', gat_heads=1, transcript_loss_weight=1.0, atac_loss_weight=1.0):
    if atac_loss != 'poisson_bce':
        raise ValueError(atac_loss)
    if not np.isfinite([theta, detection_weight, huber_beta, eps]).all() or theta <= 0 or detection_weight < 0 or (huber_beta <= 0) or (eps <= 0):
        raise ValueError('Invalid ATAC hyperparameters')
    if len(atac_scale) != sum(num_atac_targets) or len(atac_minimum) != len(atac_scale):
        raise ValueError('ATAC scale must follow exact flattened head order')
    if not np.isfinite(atac_scale).all() or not np.isfinite(atac_minimum).all() or np.any(np.array(atac_scale) <= 0) or np.any(np.array(atac_minimum) < 0):
        raise ValueError('Invalid ATAC scales')
    spEnhanceProteinMeta.__init__(self, lr=lr, num_features=num_features, num_transcript_genes=num_transcript_genes, num_protein_targets=num_atac_targets, ori_radius=ori_radius, bias=bias, graph_model=graph_model, gat_heads=gat_heads, transcript_loss_weight=transcript_loss_weight, protein_loss_weight=atac_loss_weight, protein_loss='mse', huber_beta=huber_beta)
    self._hparams.clear()
    self.register_buffer('atac_minimum', torch.tensor(atac_minimum, dtype=torch.float32))
    self.register_buffer('atac_scale', torch.tensor(atac_scale, dtype=torch.float32))
    self.atac_loss = atac_loss
    self.theta, self.detection_weight, self.eps = (theta, detection_weight, eps)

class spEnhanceLowRankAdapter(nn.Module):

    def __init__(self, nin, nout, rank):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, nin))
        self.B = nn.Parameter(torch.zeros(nout, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def weight(self):
        return self.B @ self.A

class spEnhanceRnaAtac(spEnhanceProteinMeta):

    def __init__(self, rank1=32, rank2=32, **kwargs):
        initialize_atac_observation(self, **kwargs)
        if self.graph_model != 'gcn':
            raise ValueError('GCN only')
        self.rank1, self.rank2 = (rank1, rank2)
        self.adapters = nn.ModuleDict({'conv1': spEnhanceLowRankAdapter(self.conv1.conv.in_channels, self.conv1.conv.out_channels, rank1), 'conv2': spEnhanceLowRankAdapter(self.conv2.conv.in_channels, self.conv2.conv.out_channels, rank2)})
        if hasattr(self.conv1, 'res_proj'):
            self.adapters['proj1'] = spEnhanceLowRankAdapter(self.conv1.res_proj.in_features, self.conv1.res_proj.out_features, rank1)
        self._hparams.clear()
        self.save_hyperparameters(dict(kwargs, rank1=rank1, rank2=rank2))

    def adapted_layer(self, layer, x, edge, name, proj=None):
        weight = layer.conv.lin.weight + self.adapters[name].weight()
        z = functional_call(layer.conv, {'lin.weight': weight}, (x, edge), strict=False)
        z = F.leaky_relu(z, negative_slope=0.1)
        if layer.residual:
            z = z + x
        elif hasattr(layer, 'res_proj'):
            w = layer.res_proj.weight + (self.adapters[proj].weight() if proj else 0)
            z = z + F.linear(x, w, layer.res_proj.bias)
        return z

    def encode_atac_flat(self, x, edge, dropout=False):
        z = self.adapted_layer(self.conv1, x, edge, 'conv1', 'proj1')
        z = self.adapted_layer(self.conv2, z, edge, 'conv2')
        return F.dropout(z, 0.5, training=dropout)

    def atac_nodes(self, x, dropout=None):
        b, n, c = x.shape
        side = int(n ** 0.5)
        assert side * side == n
        edge = batch_edge_index(build_grid_edge_index(side, side).to(x.device), b, n)
        z = self.encode_atac_flat(x.float().reshape(-1, c), edge, self.training if dropout is None else dropout)
        z = self.protein_branch(z, edge)
        return torch.cat([h(z) for h in self.protein_output], -1).reshape(b, n, -1)

    def forward(self, x):
        z, e, b, n = self._encode_shared(x)
        r = self.transcript_branch(z, e)
        rna = torch.cat([h(r) for h in self.transcript_output], -1).reshape(b, n, -1)
        return (rna, self.atac_nodes(x))

    def trainable_config(self):
        for n, p in self.named_parameters():
            p.requires_grad_(n.startswith(('adapters.', 'protein_branch.', 'protein_output.')))
        return [p for p in self.parameters() if p.requires_grad]

    def atac_objective(self, pred, target):
        return atac_objective(pred, target['counts'], target['exposure'], self.atac_minimum, self.atac_scale, self.atac_loss, self.theta, self.detection_weight, self.huber_beta, self.eps)

    def expected_counts(self, pred, exposure):
        return observation(pred, exposure, self.atac_minimum, self.atac_scale, self.eps)

    def training_step(self, batch, batch_idx):
        raise RuntimeError('Use the two-stage spEnhanceRnaAtac training workflow')

    def validation_step(self, batch, batch_idx):
        raise RuntimeError('Use the two-stage spEnhanceRnaAtac validation workflow')
