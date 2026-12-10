import numpy as np
import torch
from torch.utils.data import Dataset
from spenhance_isoform_hierarchy import spEnhanceGeneBackbone
from utils import get_disk_mask

class spEnhanceGeneModel(spEnhanceGeneBackbone):

    def __init__(self, objective='poisson', **kwargs):
        if objective != 'poisson':
            raise ValueError('spEnhanceIsoform gene training only supports the Poisson objective')
        super().__init__(**kwargs)
        self.objective = objective
        self.save_hyperparameters({'objective': objective})

    def terms(self, x, y):
        mask = self._cached(('gene_mask', self.ori_radius, str(self.device)), lambda: torch.tensor(get_disk_mask(self.ori_radius / 16).reshape(-1), device=self.device).bool())
        mu = self(x)[:, mask, :].mean(1) * self.count_scale
        safe = mu.clamp_min(1e-08)
        terms = {'normalized': ((mu - y) / self.count_scale).square().mean(), 'raw': (mu - y).square().mean(), 'poisson': (safe - y * safe.log()).mean()}
        return (mu, terms)

    def training_step(self, batch, idx):
        mu, d = self.terms(*batch)
        for k, v in d.items():
            self.log('train_' + k, v, on_step=False, on_epoch=True, batch_size=len(batch[0]))
        return d['poisson']

    def on_validation_epoch_start(self):
        self.vsum = torch.zeros(6, dtype=torch.float64, device=self.device)

    def validation_step(self, batch, idx):
        mu, d = self.terms(*batch)
        y = batch[1]
        n = y.numel()
        self.vsum += torch.stack([d['normalized'].double() * n, d['raw'].double() * n, d['poisson'].double() * n, mu.double().sum(), y.double().sum(), mu.new_tensor(n, dtype=torch.float64)])

    def on_validation_epoch_end(self):
        for i, k in enumerate(['normalized', 'raw', 'poisson']):
            self.log('val_' + k, self.vsum[i] / self.vsum[5])
        self.log('val_total_ratio', self.vsum[3] / self.vsum[4])
        self.log('val_pred_total', self.vsum[3])

class spEnhanceGeneDataset(Dataset):

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (np.array(self.x[i], copy=True), self.y[i])
