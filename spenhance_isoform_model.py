import copy, random, hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import pytorch_lightning as pl
from spenhance_isoform_gene import spEnhanceGeneModel
from spenhance_model import spEnhanceOutputHead, spEnhanceGCN, batch_edge_index
from spenhance_isoform_graph import build_grid_edge_index
from spenhance_isoform_graph import inference_block
from spenhance_isoform_hierarchy import group_sum
from spenhance_isoform_losses import usage_divergence
from utils import get_disk_mask

def state_hash(m):
    state = m.state_dict() if hasattr(m, 'state_dict') else m
    return hashlib.sha256(b''.join((k.encode() + v.detach().cpu().contiguous().numpy().tobytes() for k, v in sorted(state.items())))).hexdigest()

class spEnhanceResumeRNG:

    def on_save_checkpoint(self, checkpoint):
        if hasattr(self, '_isoform_metadata'):
            checkpoint['isoform_metadata'] = self._isoform_metadata
            checkpoint['model_kind'] = 'spEnhanceIsoform' if hasattr(self, 'gene') else 'spEnhanceGeneStage'
        dl = getattr(self.trainer, 'train_dataloader', None)
        checkpoint['spenhance_rng'] = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(), cuda=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None, loader=dl.generator.get_state() if getattr(dl, 'generator', None) is not None else None)

    def on_load_checkpoint(self, checkpoint):
        self._pending_rng = checkpoint.get('spenhance_rng')

    def on_train_start(self):
        z = getattr(self, '_pending_rng', None)
        if z:
            torch.set_rng_state(z['torch'].cpu())
            np.random.set_state(z['numpy'])
            random.setstate(z['python'])
            if z['cuda'] is not None and self.device.type == 'cuda':
                torch.cuda.set_rng_state_all([a.cpu() for a in z['cuda']])
            dl = self.trainer.train_dataloader
            self._pending_rng = None

class spEnhanceGeneEncoder(spEnhanceGeneModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv3 = spEnhanceGCN(512, 512, bias=False)

    def spatial_latent(self, x, edge_index=None):
        b, n, c = x.shape
        side = int(n ** 0.5)
        if edge_index is None:
            edge_index = self._cached(('edges', side, b, str(self.device)), lambda: batch_edge_index(build_grid_edge_index(side, side), b, n).to(self.device))
        z = x.float().reshape(b * n, c).to(self.device)
        return self.conv3(self.conv2(self.conv1(z, edge_index), edge_index), edge_index)

class spEnhanceGeneStage(spEnhanceResumeRNG, spEnhanceGeneEncoder):
    pass

class spEnhanceIsoform(spEnhanceResumeRNG, pl.LightningModule):

    def __init__(self, gene_kwargs, group_sizes, parent_index, iso_scale, usage_weight=0.001, lr=0.0001):
        super().__init__()
        self.save_hyperparameters()
        self.gene = spEnhanceGeneEncoder(objective='poisson', **gene_kwargs)
        self.usage_conv3 = copy.deepcopy(self.gene.conv3)
        self.output = nn.ModuleList([spEnhanceOutputHead(512, int(n), alpha=0.01, beta=0.01, bias=False) for n in group_sizes])
        self.register_buffer('parents', torch.tensor(parent_index, dtype=torch.long))
        self.register_buffer('sizes', torch.bincount(self.parents).float())
        self.register_buffer('scale', torch.tensor(iso_scale, dtype=torch.float32))
        self.register_buffer('offset', torch.zeros(len(self.sizes)))
        self.register_buffer('mask', torch.tensor(get_disk_mask(self.gene.ori_radius / 16).reshape(-1), dtype=torch.bool))
        self._edges = {}
        self.gene.requires_grad_(False)
        self.gene.eval()

    def initialize_gene(self, state):
        self.gene.load_state_dict(state)
        self.usage_conv3.load_state_dict(self.gene.conv3.state_dict())

    def train(self, mode=True):
        super().train(mode)
        self.gene.eval()
        return self

    def nodes(self, x, edges=None):
        b, n, c = x.shape
        if edges is None:
            side = int(n ** 0.5)
            assert side * side == n
            key = (side, b, str(self.device))
            if key not in self._edges:
                if len(self._edges) >= 4:
                    self._edges.clear()
                self._edges[key] = batch_edge_index(build_grid_edge_index(side, side), b, n).to(self.device)
            edges = self._edges[key]
        with torch.no_grad():
            z1 = inference_block(self.gene.conv1, x.float().reshape(b * n, c).to(self.device), edges)
            z2 = inference_block(self.gene.conv2, z1, edges)
            zg = inference_block(self.gene.conv3, z2, edges)
            G = self.gene.output[0](zg) * self.gene.count_scale * self.offset.exp()
        zu = inference_block(self.usage_conv3, z2, edges)
        zu = F.dropout(zu, 0.5, training=self.training)
        q = torch.cat([h(zu) for h in self.output], -1) * self.scale
        q = q.clamp_min(0) + 1e-08
        u = q / group_sum(q, self.parents, len(self.sizes))[:, self.parents]
        iso = G[:, self.parents] * u
        return (iso.view(b, n, -1), G.view(b, n, -1), u.view(b, n, -1))

    def forward(self, x):
        return self.nodes(x)[0]

    def terms(self, x, y):
        iso, G, u = self.nodes(x)
        mu = iso[:, self.mask].mean(1)
        gm = G[:, self.mask].mean(1)
        N = group_sum(y, self.parents, len(self.sizes))
        mse = ((mu - y) / self.scale).square().mean()
        js = usage_divergence(mu, y, self.parents, len(self.sizes), self.sizes, 'js', 10.0)
        gene = (gm.clamp_min(1e-08) - N * gm.clamp_min(1e-08).log()).mean()
        return dict(loss=mse + self.hparams.usage_weight * js, mse=mse, js=js, gene=gene, gene_mse=(gm - N).square().mean(), mu=mu, gm=gm)

    def training_step(self, batch, idx):
        d = self.terms(*batch)
        for k in ['loss', 'mse', 'js', 'gene', 'gene_mse']:
            self.log('train_' + k, d[k], on_step=False, on_epoch=True, batch_size=len(batch[0]))
        return d['loss']

    def on_validation_epoch_start(self):
        self._validation = []

    def validation_step(self, batch, idx):
        d = self.terms(*batch)
        self._validation.append((d['mu'].cpu().numpy(), batch[1].cpu().numpy()))

    def on_validation_epoch_end(self):
        from spenhance_isoform_metrics import measure
        p, y = [np.concatenate(z) for z in zip(*self._validation)]
        z = measure(p, y, self.parents.cpu().numpy(), self.scale.cpu().numpy(), len(self.sizes))
        self.last_validation = z
        for k, v in z.items():
            self.log('val_' + k, v, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.hparams.lr)

    def on_before_optimizer_step(self, opt):
        grads = [p.grad.norm() for p in self.parameters() if p.grad is not None]
        if not grads or not torch.isfinite(torch.stack(grads)).all():
            raise FloatingPointError('Missing/nonfinite trainable gradients')
        assert all((p.grad is None for p in self.gene.parameters()))
