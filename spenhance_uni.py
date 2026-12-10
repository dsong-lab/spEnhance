from spenhance_uni_config import resolve_uni_tiling
import contextlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from huggingface_hub import login
Image.MAX_IMAGE_PIXELS = None
UNI_PATCH_SIZE = 224
UNI_TOKEN_SIZE = 16
UNI_TOKEN_GRID = UNI_PATCH_SIZE // UNI_TOKEN_SIZE

def _pad_to_multiple(img, multiple=UNI_PATCH_SIZE, mode='reflect'):
    h, w = img.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return img
    pad_spec = ((0, pad_h), (0, pad_w), (0, 0))
    if mode == 'constant':
        out = np.pad(img, pad_spec, mode='constant', constant_values=0)
    elif mode in {'reflect', 'edge', 'symmetric'}:
        out = np.pad(img, pad_spec, mode=mode)
    else:
        raise ValueError(f"Unsupported pad_mode={mode!r}. Use 'reflect', 'edge', 'symmetric', or 'constant'.")
    assert out.shape[0] % multiple == 0
    assert out.shape[1] % multiple == 0
    return out

def _make_blend_window(size, mode='uniform', min_weight=0.05):
    if size < 1:
        raise ValueError('Window size must be positive')
    if not np.isfinite(min_weight) or not 0 < min_weight <= 1:
        raise ValueError('min_weight must be finite and in (0, 1]')
    if mode == 'uniform':
        window = np.ones((size, size), dtype=np.float32)
    elif mode == 'gaussian':
        coordinates = np.arange(size) - (size - 1) / 2
        window = np.exp(-(coordinates[:, None] ** 2 + coordinates[None, :] ** 2) / (2 * (size / 4) ** 2))
        window = (window / window.max()).astype(np.float32)
    elif mode == 'hann':
        one_d = np.hanning(size).astype(np.float32)
        window = np.outer(one_d, one_d)
        if window.max() > 0:
            window /= window.max()
        window = np.maximum(window, np.float32(min_weight))
    else:
        raise ValueError(f'Unsupported blend mode: {mode!r}')
    return window.astype(np.float32, copy=False)

class _OverlapROIDataset(Dataset):

    def __init__(self, img, coords, transform, patch_size=UNI_PATCH_SIZE):
        self.img = img
        self.coords = coords
        self.transform = transform
        self.patch_size = patch_size

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        y, x = self.coords[idx]
        patch = self.img[y:y + self.patch_size, x:x + self.patch_size]
        if patch.shape[0] != self.patch_size or patch.shape[1] != self.patch_size:
            raise RuntimeError(f'Unexpected crop shape {patch.shape} at (y={y}, x={x}).')
        patch = Image.fromarray(patch.astype(np.uint8, copy=False), mode='RGB')
        patch = self.transform(patch)
        return (patch, torch.tensor([y, x], dtype=torch.int64))

def _extract_patch_tokens(model, batch):
    tokens = model.forward_features(batch)
    if isinstance(tokens, dict):
        if 'x_norm_patchtokens' in tokens:
            patch_tokens = tokens['x_norm_patchtokens']
        elif 'x' in tokens:
            tokens = tokens['x']
            n_prefix = int(getattr(model, 'num_prefix_tokens', 1))
            patch_tokens = tokens[:, n_prefix:, :]
        else:
            raise RuntimeError('UNI forward_features() returned a dict, but no recognized patch-token field was found.')
    else:
        n_prefix = int(getattr(model, 'num_prefix_tokens', 1))
        patch_tokens = tokens[:, n_prefix:, :]
    if patch_tokens.ndim != 3:
        raise RuntimeError(f'Expected patch tokens [B, N, C], got {tuple(patch_tokens.shape)}')
    b, n, c = patch_tokens.shape
    grid = int(round(np.sqrt(n)))
    if grid * grid != n:
        raise RuntimeError(f'Patch-token count {n} is not a square number; cannot construct a 2-D token map.')
    if grid != UNI_TOKEN_GRID:
        raise RuntimeError(f'Expected a {UNI_TOKEN_GRID}x{UNI_TOKEN_GRID} UNI token grid for 224x224 input, but got {grid}x{grid}.')
    return patch_tokens.reshape(b, grid, grid, c)

def main(prefix, login_value, stride=None, batch_size=32, num_workers=0, blend=None, min_blend_weight=0.05, pad_mode='reflect', use_amp=False, device=None, tiling=None):
    stride, blend = resolve_uni_tiling(tiling, stride, blend)
    _make_blend_window(UNI_TOKEN_GRID, blend, min_blend_weight)
    patch_size = UNI_PATCH_SIZE
    token_size = UNI_TOKEN_SIZE
    token_grid = UNI_TOKEN_GRID
    if stride <= 0 or stride > patch_size:
        raise ValueError(f'stride must be in [1, {patch_size}], got {stride}')
    if stride % token_size != 0:
        raise ValueError(f'stride={stride} must be divisible by UNI token size {token_size}.')
    if patch_size % stride != 0:
        raise ValueError(f'For output-shape compatibility, stride must divide {patch_size}. Recommended: 112 (50% overlap) or 224 (non-overlapping).')
    if batch_size <= 0:
        raise ValueError('batch_size must be > 0')
    if login_value:
        login(login_value)
    device = torch.device(device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'UNI device: {device}')
    model = timm.create_model('hf-hub:MahmoodLab/uni', pretrained=True, init_values=1e-05, dynamic_img_size=True)
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    model.eval()
    model.to(device)
    image_path = Path(f'{prefix}he.jpg')
    with Image.open(image_path) as pil_img:
        img = np.asarray(pil_img.convert('RGB'))
    original_h, original_w = img.shape[:2]
    img = _pad_to_multiple(img, patch_size, mode=pad_mode)
    padded_h, padded_w = img.shape[:2]
    print(f'Histology image: original=({original_h}, {original_w}), padded=({padded_h}, {padded_w}), stride={stride}')
    ys = list(range(0, padded_h - patch_size + 1, stride))
    xs = list(range(0, padded_w - patch_size + 1, stride))
    coords = [(y, x) for y in ys for x in xs]
    if not coords:
        raise RuntimeError('No UNI tiles were generated from the input image.')
    print(f'UNI sliding windows: {len(ys)} rows x {len(xs)} cols = {len(coords):,} tiles')
    dataset = _OverlapROIDataset(img, coords, transform, patch_size=patch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == 'cuda', persistent_workers=num_workers > 0)
    out_h = padded_h // token_size
    out_w = padded_w // token_size
    blend_window = _make_blend_window(token_grid, mode=blend, min_weight=min_blend_weight)
    feature_sum = None
    weight_sum = np.zeros((out_h, out_w), dtype=np.float32)
    if use_amp and device.type == 'cuda':
        amp_context = lambda: torch.autocast(device_type='cuda', dtype=torch.float16)
    else:
        amp_context = contextlib.nullcontext
    with torch.inference_mode():
        for batch_idx, (batch, batch_coords) in enumerate(loader):
            batch = batch.to(device, non_blocking=True)
            with amp_context():
                patch_features = _extract_patch_tokens(model, batch)
            patch_features = patch_features.float().cpu().numpy()
            batch_coords = batch_coords.numpy()
            if feature_sum is None:
                channels = patch_features.shape[-1]
                feature_sum = np.zeros((channels, out_h, out_w), dtype=np.float32)
                print(f'UNI token feature map: C={channels}, spatial=({out_h}, {out_w})')
            for feat, (y, x) in zip(patch_features, batch_coords):
                fy = int(y) // token_size
                fx = int(x) // token_size
                feat_chw = np.transpose(feat, (2, 0, 1))
                feature_sum[:, fy:fy + token_grid, fx:fx + token_grid] += feat_chw * blend_window[None, :, :]
                weight_sum[fy:fy + token_grid, fx:fx + token_grid] += blend_window
            if (batch_idx + 1) % 50 == 0 or batch_idx + 1 == len(loader):
                print(f'Processed {min((batch_idx + 1) * batch_size, len(coords)):,} / {len(coords):,} UNI tiles')
    if feature_sum is None:
        raise RuntimeError('UNI inference produced no features.')
    if np.any(weight_sum <= 0):
        n_bad = int(np.sum(weight_sum <= 0))
        raise RuntimeError(f'Overlap fusion left {n_bad} global token locations uncovered.')
    feature_sum /= weight_sum[None, :, :]
    embs = [feature_sum[i] for i in range(feature_sum.shape[0])]
    return embs
if __name__ == '__main__':
    raise SystemExit('Use extract_features_uni.py to extract UNI features, or import this module and call main().')
