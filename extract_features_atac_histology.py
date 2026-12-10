from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
import argparse
from datetime import datetime, timezone
import hashlib, json, os, pickle, shutil
from importlib import metadata
import numpy as np

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1024 * 1024), b''):
            h.update(c)
    return h.hexdigest()

def reduce_histology(array, components, seed):
    from sklearn.decomposition import PCA
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError('Invalid pretrained features')
    c, h, w = array.shape
    x = array.reshape(c, -1).T
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(x), size=min(50000, len(x)), replace=False)
    k = min(components, len(ids), c)
    pca = PCA(n_components=k, svd_solver='randomized', random_state=seed).fit(x[ids])
    out = np.empty((len(x), k), np.float32)
    for start in range(0, len(x), 8192):
        out[start:start + 8192] = pca.transform(x[start:start + 8192])
    return (out.T.reshape(k, h, w), pca)

def uni_cache_manifest():
    from huggingface_hub.constants import HF_HUB_CACHE
    repo = Path(HF_HUB_CACHE) / 'models--MahmoodLab--uni'
    ref = repo / 'refs/main'
    if not ref.is_file():
        return {'revision_verified': False, 'reason': 'No cache main ref found'}
    revision = ref.read_text().strip()
    snapshot = repo / 'snapshots' / revision
    files = {str(p.relative_to(snapshot)): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in snapshot.rglob('*') if p.is_file() and p.suffix in ('.bin', '.safetensors', '.json')}
    return {'revision_verified': bool(files), 'cache_main_revision': revision, 'files': files}

def main(a=None):
    from spenhance_uni_config import DEFAULT_UNI_TILING, UNI_TILING_MODES, resolve_uni_tiling
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uni-tiling', choices=UNI_TILING_MODES, default=DEFAULT_UNI_TILING)
    p.add_argument('--image', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--vit-weights-dir', required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--components', type=int, default=30)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--max-image-pixels', type=int, default=300000000, help='Memory preflight guard; raise explicitly only after resource review')
    a = p.parse_args() if a is None else a
    from PIL import Image
    import torch
    from extract_features_vit import get_embeddings_shift, smoothen_embeddings
    from spenhance_uni import main as extract_uni
    tiling = getattr(a, 'uni_tiling', DEFAULT_UNI_TILING)
    stride, blend = resolve_uni_tiling(tiling)
    source = Path(a.image).resolve()
    output = Path(a.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    weights = Path(a.vit_weights_dir).resolve()
    paths = [weights / name for name in ('vit256_small_dino.pth', 'vit4k_xs_dino.pth')]
    if not all((p.is_file() for p in paths)):
        raise FileNotFoundError('Both pretrained HIPT weights are required')
    with Image.open(source) as im:
        w, h = im.size
    if h * w > a.max_image_pixels:
        raise ValueError('Image exceeds reviewed extraction memory guard')
    if min(h, w) <= 256:
        raise ValueError('Prepared image must be >256 pixels per side')
    if a.components < 1:
        raise ValueError('components must be positive')
    output.mkdir(parents=True)
    meta = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(), 'args': vars(a), 'image_path': str(source), 'image_sha256': digest(source), 'image_shape': [h, w], 'input_channels': ['vit_cls', 'vit_sub', 'uni_his'], 'weights_sha256': {p.name: digest(p) for p in paths}, 'pca_policy': 'histology-only sample of <=50000 pixels, <=30 components by default; no molecular labels', 'uni': {'tiling': tiling, 'stride': stride, 'batch': 32, 'blend': blend, 'min_weight': 0.05, 'gaussian_sigma_tokens': 3.5 if blend == 'gaussian' else None, 'amp': False}}
    meta['versions'] = {name: metadata.version(name) for name in ('torch', 'torchvision', 'timm', 'huggingface-hub', 'numpy', 'scikit-learn')}
    manifest = output / 'histology_manifest.json'
    try:
        os.environ['SPENHANCE_VIT_DIR'] = str(weights)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        with Image.open(source) as im:
            img = np.asarray(im.convert('RGB'))
        pad_h = -h % 16
        pad_w = -w % 16
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        work_h, work_w = img.shape[:2]
        prefix = str(output) + os.sep
        Image.fromarray(img).save(output / 'he.png')
        (output / 'he.jpg').symlink_to('he.png')
        meta.update(working_image=str(output / 'he.png'), working_image_sha256=digest(output / 'he.png'), working_image_shape=[work_h, work_w], padding_bottom_right=[pad_h, pad_w], coordinate_transform='identity; lossless bottom/right edge padding only')
        cls, sub = get_embeddings_shift(img, pretrained=True, device=a.device)
        vit = {'cls': cls, 'sub': sub}
        vit = smoothen_embeddings(vit, size=16, kernel='uniform', groups=['cls'], method='cv', device=a.device)
        vit = smoothen_embeddings(vit, size=4, kernel='uniform', groups=['sub'], method='cv', device=a.device)
        vit = np.concatenate([np.asarray(vit['cls']), np.asarray(vit['sub'])], axis=0).astype(np.float32)
        reduced_vit, pca_vit = reduce_histology(vit, a.components, a.seed)
        del vit, cls, sub, img
        torch.cuda.empty_cache()
        uni = np.asarray(extract_uni(prefix, None, device=a.device, tiling=tiling, batch_size=32, num_workers=0, min_blend_weight=0.05, pad_mode='reflect', use_amp=False), dtype=np.float32)
        uni = uni[:, :work_h // 16, :work_w // 16]
        reduced_uni, pca_uni = reduce_histology(uni, a.components, a.seed)
        meta['uni_cache'] = uni_cache_manifest()
        if reduced_uni.shape[1:] != reduced_vit.shape[1:]:
            raise ValueError('ViT/UNI geometry mismatch')
        file = output / 'embeddings-hist-only.pickle'
        with file.open('wb') as f:
            pickle.dump({'vit': reduced_vit, 'uni': reduced_uni}, f)
        with (output / 'histology_pca.pickle').open('wb') as f:
            pickle.dump({'vit': pca_vit, 'uni': pca_uni}, f)
        meta.update(status='complete', pretrained_extraction=True, embedding_sha256=digest(file), shapes={'vit': list(reduced_vit.shape), 'uni': list(reduced_uni.shape)}, extraction_source_sha256={str(p.relative_to(ROOT)): digest(p) for p in ROOT.glob('*.py')})
    except Exception as exc:
        meta.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        meta['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest.write_text(json.dumps(meta, indent=2) + '\n')
if __name__ == '__main__':
    main()
