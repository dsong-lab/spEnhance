from pathlib import Path
import json
import numpy as np
from scipy import sparse
from spenhance_rna_atac_data import digest, write

def geometry(path, nspots, exposure, latent_shape=None):
    root = Path(path)
    with np.load(root / 'geometry.npz') as z:
        g = {k: z[k] for k in z.files}
    protocol = json.loads((root / 'protocol.json').read_text())
    parent = g['parent']
    rc = g['rc']
    shape = tuple(g['shape'])
    if parent.shape != (len(rc),) or parent.min() < 0 or parent.max() >= nspots:
        raise ValueError('Invalid parent mapping')
    if len(np.unique(rc, axis=0)) != len(rc) or (rc < 0).any() or (rc >= np.array(shape)).any():
        raise ValueError('Invalid native-bin geometry')
    if not np.array_equal(np.bincount(parent, minlength=nspots), g['parent_n_children']):
        raise ValueError('Parent child count mismatch')
    if np.any(g['parent_n_children'] <= 0):
        raise ValueError('Every source spot must have observed children')
    np.testing.assert_array_equal(g['exposure64'], exposure)
    if g['ssim_centers'].shape != shape:
        raise ValueError('Invalid SSIM domain')
    from scipy.ndimage import binary_erosion
    mask = np.zeros(shape, bool)
    mask[rc[:, 0], rc[:, 1]] = True
    np.testing.assert_array_equal(g['ssim_centers'], binary_erosion(mask, structure=np.ones((7, 7)), border_value=0))
    W = sparse.load_npz(root / 'weights.npz')
    if W.shape[0] != len(parent) or (latent_shape is not None and W.shape[1] != int(np.prod(latent_shape))):
        raise ValueError('Projection shape mismatch')
    if not np.isfinite(W.data).all() or (W.data < 0).any():
        raise ValueError('Invalid observation weights')
    np.testing.assert_allclose(np.asarray(W.sum(1)).ravel(), 1, atol=3e-07, rtol=0)
    return (g, W, protocol)

def selected_head(head, latent, start, stop):
    import torch.nn.functional as F
    bias = None if head.linear.bias is None else head.linear.bias[start:stop]
    return head.act(F.linear(latent, head.linear.weight[start:stop], bias)) + head.beta
