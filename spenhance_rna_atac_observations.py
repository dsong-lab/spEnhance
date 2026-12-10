from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset
from spenhance_data import spEnhanceSpotDataset

def validate_counts(values):
    x = np.asarray(values)
    if x.ndim != 2 or min(x.shape) < 1 or (not np.isfinite(x).all()):
        raise ValueError('Counts must be a finite nonempty matrix')
    if (x < 0).any() or not np.equal(x, np.floor(x)).all():
        raise ValueError('Raw nonnegative integer fragment counts required')
    if (x > 2 ** 24).any():
        raise ValueError('Counts exceed exact float32 integer range')
    return x

def count_split(counts, seed=1, train_fraction=0.5):
    x = validate_counts(counts).astype(np.int64)
    if not 0 < train_fraction < 1:
        raise ValueError('train_fraction must lie strictly between zero and one')
    train = np.random.default_rng(seed).binomial(x, train_fraction)
    return (train, x - train)

def simulate_poisson_counts(intensity, seed):
    x = np.asarray(intensity, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or (not np.isfinite(x).all()) or (x < 0).any():
        raise ValueError('Simulation intensity must be finite, nonnegative and nonempty')
    y = np.random.default_rng(seed).poisson(x)
    return validate_counts(y).astype(np.int64)

@dataclass
class spEnhanceAtacScale:
    minimum: np.ndarray
    scale: np.ndarray
    train_exposure: np.ndarray
    train_fraction: float
    smoothing: float

    @classmethod
    def fit(cls, train, train_fraction=0.5, depth_offset=True):
        x = validate_counts(train).astype(np.float64)
        if not 0 < train_fraction < 1:
            raise ValueError('Invalid split fraction')
        if depth_offset:
            totals = x.sum(1)
            median = float(np.median(totals))
            if median <= 0:
                raise ValueError('Median training depth is zero; review feature selection/QC')
            alpha = 0.01 * median
            exposure = (totals + alpha) / np.median(totals + alpha)
        else:
            alpha, exposure = (0.0, np.ones(len(x)))
        u = x / exposure[:, None]
        minimum = u.min(0)
        scale = np.maximum(u.max(0) - minimum, 1.0)
        return cls(minimum.astype(np.float32), scale.astype(np.float32), exposure.astype(np.float32), train_fraction, alpha)

    def exposure(self, split):
        if split not in ('train', 'val'):
            raise ValueError(split)
        ratio = 1.0 if split == 'train' else (1 - self.train_fraction) / self.train_fraction
        return self.train_exposure * ratio

    def metadata(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

class spEnhanceAtacDataset(Dataset):

    def __init__(self, patches, counts, exposure):
        self.patches = patches
        self.counts = torch.as_tensor(validate_counts(counts), dtype=torch.float32)
        self.exposure = torch.as_tensor(exposure, dtype=torch.float32)
        self.locs = patches.locs
        if len(self.counts) != len(patches) or self.exposure.shape != (len(patches),):
            raise ValueError('Counts/exposure/patch row mismatch')
        if not torch.isfinite(self.exposure).all() or (self.exposure <= 0).any():
            raise ValueError('Exposure must be finite and positive')

    def __len__(self):
        return len(self.counts)

    def __getitem__(self, i):
        return (self.patches.x[i], {'counts': self.counts[i], 'exposure': self.exposure[i]})

class spEnhancePairedAtacDataset(Dataset):

    def __init__(self, rna, atac):
        if len(rna) != len(atac) or not np.array_equal(rna.locs, atac.locs):
            raise ValueError('Paired RNA/ATAC requires identical locations and order')
        self.rna, self.atac = (rna, atac)

    def __len__(self):
        return len(self.rna)

    def __getitem__(self, i):
        x, y = self.rna[i]
        return (x, y, self.atac[i][1])
