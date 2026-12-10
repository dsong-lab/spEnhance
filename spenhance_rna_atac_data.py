from datetime import datetime, timezone
import hashlib
from importlib import metadata as package_metadata
import json, os, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def write(path, value):

    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v.resolve())
        raise TypeError(type(v).__name__)
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + '\n')
    temp.replace(path)

def inputs(paths):
    return [dict(path=str(Path(p).resolve()), sha256=digest(p)) for p in paths]

def execution_stamp():
    root = Path(__file__).resolve().parent
    files = list(root.glob('*.py'))
    versions = {}
    for package in ['numpy', 'pandas', 'scipy', 'torch', 'torch-geometric', 'pytorch-lightning', 'osqp']:
        try:
            versions[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            versions[package] = None
    return dict(python=sys.version, executable=sys.executable, versions=versions, source_sha256={str(p.relative_to(root)): digest(p) for p in files if '__pycache__' not in p.parts})

def output_dir(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path

def load_prepared(path):
    from spenhance_rna_atac_observations import validate_counts
    p = Path(path)
    meta = json.loads((p / 'prepared.json').read_text())
    required = {f'{m}_{split}.npy' for m in ['rna', 'atac'] for split in ['train', 'val']} | {'atac_scaling.npz', 'locs.csv', 'radius.txt'}
    if not required.issubset(meta['files']):
        raise ValueError('Prepared manifest must pin all consumed arrays and geometry')
    for name, expected in meta['files'].items():
        if Path(name).name != name or not (p / name).resolve().is_relative_to(p.resolve()):
            raise ValueError('Unsafe prepared-file path')
        if digest(p / name) != expected:
            raise ValueError('Prepared hash mismatch: ' + name)
    arrays = {f'{m}_{s}': np.load(p / f'{m}_{s}.npy', mmap_mode='r') for m in ['rna', 'atac'] for s in ['train', 'val']}
    n = len(meta['spot_ids'])
    if len(set(meta['spot_ids'])) != n:
        raise ValueError('Duplicate spots')
    for m in ['rna', 'atac']:
        names = meta[m + '_names']
        if len(set(names)) != len(names) or sum(meta[m + '_head_sizes']) != len(names):
            raise ValueError('Invalid feature/head order')
        for s in ['train', 'val']:
            x = arrays[m + '_' + s]
            if x.shape != (n, len(names)):
                raise ValueError('Prepared shape/order mismatch')
            validate_counts(x)
    with np.load(p / 'atac_scaling.npz') as z:
        from spenhance_rna_atac_observations import spEnhanceAtacScale
        scale = spEnhanceAtacScale(z['minimum'], z['scale'], z['train_exposure'], float(z['train_fraction']), float(z['smoothing']))
    if scale.minimum.shape != (len(meta['atac_names']),) or scale.scale.shape != scale.minimum.shape or scale.train_exposure.shape != (n,) or (not 0 < scale.train_fraction < 1) or (not np.isfinite(scale.train_exposure).all()) or (scale.train_exposure <= 0).any() or (not np.isfinite(scale.scale).all()) or (scale.scale <= 0).any() or (not np.isfinite(scale.minimum).all()) or (scale.minimum < 0).any():
        raise ValueError('Invalid frozen ATAC scaling')
    return (meta, arrays, scale)

def build(prepared, features):
    from spenhance_data import spEnhanceSpotDataset
    from spenhance_multimodal_data import load_embeddings, load_locs, validate_geometry, normalize_matrix
    from spenhance_rna_atac_observations import spEnhanceAtacDataset, spEnhancePairedAtacDataset
    p = Path(prepared)
    f = Path(features)
    meta, arrays, scale = load_prepared(p)
    hist = json.loads((f / 'histology_manifest.json').read_text())
    if hist.get('status') != 'complete' or not hist.get('pretrained_extraction') or hist.get('input_channels') != ['vit_cls', 'vit_sub', 'uni_his'] or (hist.get('embedding_sha256') != digest(f / 'embeddings-hist-only.pickle')):
        raise ValueError('Verified pretrained ViT+UNI histology-only provenance required')
    embs = load_embeddings(f / 'embeddings-hist-only.pickle', ['vit', 'uni']).copy()
    mean = np.nanmean(embs, (0, 1))
    std = np.nanstd(embs, (0, 1))
    embs -= mean
    embs /= std + 1e-12
    locs = load_locs(p / 'locs.csv', pd.Index(meta['spot_ids']), f / 'he.png', embs.shape[:2])
    radius = float((p / 'radius.txt').read_text())
    validate_geometry(embs, locs, len(meta['spot_ids']), radius / 16, 'RNA-ATAC')
    rt, rv, _, _ = normalize_matrix(arrays['rna_train'], arrays['rna_val'], 'separate')
    ds = spEnhanceSpotDataset(embs, rt, locs, radius / 16)
    train = spEnhancePairedAtacDataset(ds, spEnhanceAtacDataset(ds, arrays['atac_train'], scale.exposure('train')))
    val = spEnhancePairedAtacDataset(ds.with_targets(rv), spEnhanceAtacDataset(ds, arrays['atac_val'], scale.exposure('val')))
    kw = dict(lr=0.0001, num_features=embs.shape[-1], num_transcript_genes=meta['rna_head_sizes'], num_atac_targets=meta['atac_head_sizes'], ori_radius=radius, atac_minimum=scale.minimum.tolist(), atac_scale=scale.scale.tolist(), graph_model='gcn', gat_heads=1, detection_weight=0.1, huber_beta=1.0)
    return (train, val, kw, scale, meta, arrays)

def prepare(a):
    from spenhance_rna_atac_observations import count_split, simulate_poisson_counts, spEnhanceAtacScale
    src = Path(a.source_prepared)
    meta, arrays, scale = load_prepared(src)
    check_prepared_profile(meta)
    out = output_dir(a.output_dir)
    for name in meta['files']:
        source = (src / name).resolve()
        if not source.is_relative_to(src.resolve()):
            raise ValueError('Unsafe prepared-file path')
        shutil.copy2(source, out / name)
    record = dict(model='spEnhanceRnaAtac', variant='simulated-poisson', source_prepared=str(src.resolve()), source_sha256=digest(src / 'prepared.json'), RNA_unchanged=True, features_unchanged=True, scaling='frozen TRAIN scaling', new_Poisson_sampling=False, imported_exact_splits=True, execution=execution_stamp())
    if a.atac_intensity:
        if scale.train_fraction != 0.5 and (not a.refit_scaling):
            raise ValueError('New label generation requires half-split scaling or explicit --refit-scaling')
        tab = pd.read_csv(a.atac_intensity, index_col=0)
        if not tab.index.is_unique or not tab.columns.is_unique or tab.index.tolist() != meta['spot_ids']:
            raise ValueError('Intensity IDs/order mismatch')
        x = tab.loc[:, meta['atac_names']].to_numpy(dtype=float)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('Invalid continuous intensity')
        full = simulate_poisson_counts(x, a.simulation_seed)
        train, val = count_split(full, a.split_seed, 0.5)
        if a.keep_validation:
            val = arrays['atac_val']
        for key, value in [('atac_train', train), ('atac_val', val)]:
            np.save(out / (key + '.npy'), np.asarray(value, dtype=np.float32))
        if a.refit_scaling:
            scale = spEnhanceAtacScale.fit(train, 0.5, True)
            np.savez(out / 'atac_scaling.npz', **vars(scale))
            record['scaling'] = 'explicit selected-TRAIN refit'
        record.update(new_Poisson_sampling=True, imported_exact_splits=False, simulation_seed=a.simulation_seed, split_seed=a.split_seed, intensity=inputs([a.atac_intensity])[0], primary_ATAC_validation='frozen source labels, not complementary' if a.keep_validation else 'new complementary split')
        meta.update(atac_total_counts=int(np.asarray(train, dtype=float).sum() + np.asarray(val, dtype=float).sum()), count_conservation=not a.keep_validation, primary_ATAC_validation_is_new_complement=not a.keep_validation)
    meta['atac_pipeline'] = record
    meta['simulated_counts'] = True
    meta['files'] = {name: digest(out / name) for name in meta['files']}
    write(out / 'prepared.json', meta)
    write(out / 'prepare_manifest.json', record)
    load_prepared(out)

def check_prepared_profile(meta):
    declared = meta.get('atac_pipeline', {}).get('variant')
    if declared and declared != 'simulated-poisson':
        raise ValueError('spEnhanceRnaAtac requires the simulated-poisson prepared profile')
    if meta.get('simulated_counts') is False or 'simulat' not in json.dumps(meta).lower():
        raise ValueError('Explicit simulated-count provenance is required')

def add_preparation_parsers(sub):
    q = sub.add_parser('features', help='Extract pretrained ViT and UNI features')
    from spenhance_uni_config import DEFAULT_UNI_TILING, UNI_TILING_MODES
    q.add_argument('--uni-tiling', choices=UNI_TILING_MODES, default=DEFAULT_UNI_TILING)
    for name in ['image', 'output-dir', 'vit-weights-dir']:
        q.add_argument('--' + name, required=True)
    q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    q.add_argument('--components', type=int, default=30)
    q.add_argument('--seed', type=int, default=1)
    q.add_argument('--max-image-pixels', type=int, default=300000000)
    from extract_features_atac_histology import main as extract_histology
    q.set_defaults(func=extract_histology)
    q = sub.add_parser('prepare', help='Import verified simulated-count splits or explicitly generate new counts')
    for name in ['source-prepared', 'output-dir']:
        q.add_argument('--' + name, required=True)
    q.add_argument('--atac-intensity')
    q.add_argument('--keep-validation', action='store_true')
    q.add_argument('--refit-scaling', action='store_true')
    q.add_argument('--simulation-seed', type=int, default=20261017)
    q.add_argument('--split-seed', type=int, default=1)
    q.set_defaults(func=prepare)
