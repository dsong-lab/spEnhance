import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import numpy as np
import pytorch_lightning as pl
import torch
from spenhance_data import spEnhanceSpotDataset, pad_sliding
from spenhance_multimodal_data import spEnhancePairedDataset, input_path, load_embeddings, load_groups, load_locs, load_measurements, normalize, parse_feature_names, safe_name, validate_geometry, validate_tables
from spenhance_multimodal_inference import predict
from spenhance_multimodal_model import spEnhanceProteinMeta
from spenhance_multimodal_training import independent_loaders
from spenhance_training import load_rna_model
from utils import read_string, save_pickle

@dataclass(frozen=True)
class spEnhanceProteinMetaResult:
    output_dir: str
    rna_predictions: str
    modality_predictions: str
    checkpoints: list[str]
    sampling: str

def _fit_state(kwargs):
    return _fit_model(**kwargs)

def _fit_model(embs, train_rna, val_rna, train_modality, val_modality, locs_RNA, locs_modality, radius, model_kwargs, prefix, batch_size, epochs, load_saved, device, sampling):
    rna = spEnhanceSpotDataset(embs, train_rna, locs_RNA, radius)
    modality = spEnhanceSpotDataset(embs, train_modality, locs_modality, radius)
    validation = {'rna': rna.with_targets(val_rna), 'modality': modality.with_targets(val_modality)}
    train = {'rna': rna, 'modality': modality}
    extra = {}
    if sampling == 'paired':
        train = spEnhancePairedDataset(**train)
        validation = spEnhancePairedDataset(**validation)
    else:
        extra['loader_factory'] = independent_loaders
    checkpoint = Path(prefix) / 'model.ckpt'
    if epochs == 0 and (not (load_saved and checkpoint.is_file())):
        raise ValueError('epochs=0 requires --load_saved and an existing checkpoint for every state')
    if load_saved and checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        mismatched = [key for key, value in model_kwargs.items() if saved['hyper_parameters'].get(key) != value]
        if mismatched:
            raise ValueError(f'Checkpoint configuration differs: {mismatched}')
    model = load_rna_model(model_class=spEnhanceProteinMeta, model_kwargs=model_kwargs, dataset=train, val_dataset=validation, prefix=prefix, batch_size=batch_size, epochs=epochs, load_saved=load_saved, device=device, **extra)
    model.eval()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return model

def impute_multimodal(embs, cnts_train, cnts_val, modality_train, modality_val, locs_RNA, locs_modality, radius, transcript_cluster_size, modality_cluster_size, ori_radius, epochs, batch_size, prefix, *, modality='protein', run_name=None, graph_model='gcn', gat_heads=1, transcript_loss_weight=1.0, modality_loss_weight=1.0, modality_loss='mse', huber_beta=1.0, val_normalization='separate', n_states=1, load_saved=False, device='cuda', n_jobs=1, sampling='paired', tile_size=None):
    modality = safe_name(modality)
    if modality == 'transcript':
        raise ValueError("modality='transcript' would collide with the RNA output directory")
    run_name = safe_name(run_name or f'transcript_{modality}_bimodal_input')
    prefix = str(Path(prefix).expanduser().resolve())
    if sampling not in {'paired', 'independent-cycle'}:
        raise ValueError('sampling must be paired or independent-cycle')
    if device not in {'cpu', 'cuda'}:
        raise ValueError('device must be cpu or cuda')
    if epochs < 0 or n_states < 1 or batch_size < 1:
        raise ValueError('epochs must be nonnegative; n_states and batch_size must be positive')
    if not np.isfinite(ori_radius) or ori_radius < 16 or radius != ori_radius / 16:
        raise ValueError('radius must equal ori_radius / 16, with ori_radius >= 16')
    if embs.ndim != 3 or embs.dtype.kind != 'f' or min(embs.shape) < 1 or (not np.isfinite(embs).all()):
        raise ValueError('embs must be a finite floating H x W x C array')
    for label, train, val, locs, sizes in (('RNA', cnts_train, cnts_val, locs_RNA, transcript_cluster_size), (modality, modality_train, modality_val, locs_modality, modality_cluster_size)):
        validate_tables(train, val, label)
        if not sizes or any((not isinstance(n, (int, np.integer)) or n < 1 for n in sizes)) or sum(sizes) != train.shape[1]:
            raise ValueError(f'{label}: head sizes must cover exactly the ordered features')
        if any((not isinstance(n, str) or not n or n in {'.', '..'} or ('/' in n) or ('\\' in n) for n in train.columns)):
            raise ValueError(f'{label}: feature names must be safe filenames')
        validate_geometry(embs, locs, len(train), radius, label)
    if sampling == 'paired' and (not cnts_train.index.equals(modality_train.index) or not np.array_equal(locs_RNA, locs_modality)):
        raise ValueError("Paired sampling requires identical spot IDs/order and coordinates. For independent observations explicitly select sampling='independent-cycle'.")
    tile = max(min(embs.shape[:2]) // 20, 1) if tile_size is None else tile_size
    if not isinstance(tile, (int, np.integer)) or tile < 2 or tile > min(embs.shape[:2]):
        raise ValueError('Inference graph tiles must have side length >=2 and fit the grid. The default requires both grid dimensions >=40; specify --tile-size for smaller grids.')
    rna_names, modality_names = (list(cnts_train.columns), list(modality_train.columns))
    normalized = normalize(embs, *(t.to_numpy().astype(np.float32) for t in (cnts_train, cnts_val, modality_train, modality_val)), val_normalization)
    embs, train_rna, rna_range, val_rna, train_modality, modality_range, val_modality = normalized
    model_kwargs = dict(num_features=embs.shape[-1], num_transcript_genes=transcript_cluster_size, num_protein_targets=modality_cluster_size, ori_radius=ori_radius, lr=0.0001, graph_model=graph_model, gat_heads=gat_heads, transcript_loss_weight=transcript_loss_weight, protein_loss_weight=modality_loss_weight, protein_loss=modality_loss, huber_beta=huber_beta)
    state_root = Path(prefix) / f'states_{run_name}'
    state_args = [dict(embs=embs, train_rna=train_rna, val_rna=val_rna, train_modality=train_modality, val_modality=val_modality, locs_RNA=locs_RNA, locs_modality=locs_modality, radius=radius, model_kwargs=model_kwargs, prefix=str(state_root / f'{index:02d}-val') + os.sep, batch_size=batch_size, epochs=epochs, load_saved=load_saved, device=device, sampling=sampling) for index in range(n_states)]
    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states
    if n_jobs == 1:
        models = [_fit_state(args) for args in state_args]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            models = pool.map(_fit_state, state_args)
    from utils import get_disk_mask
    mask_size = get_disk_mask(radius).sum()
    rna_range, modality_range = (np.stack(rna_range, -1), np.stack(modality_range, -1))
    rna_range /= mask_size
    modality_range /= mask_size
    save_pickle({'rna_names': rna_names, 'modality_names': modality_names, 'rna_range': rna_range, 'modality_range': modality_range, 'mask_size': int(mask_size), 'modality': modality}, str(Path(prefix) / 'multimodal_output_metadata.pickle'))
    stride = max(tile // 2, 1)
    predict(h=embs.shape[0], w=embs.shape[1], img_feature=pad_sliding(embs, kernel_size=tile, stride=stride), model_list=models, transcript_names=rna_names, protein_names=modality_names, prefix=prefix, run_name=run_name, modality_label=modality, y_range_transcript=rna_range, y_range_protein=modality_range, patch_size=tile, stride=stride, batch_size=batch_size, device=device)
    prediction_root = Path(prefix) / f'Prediction_val_{run_name}'
    return spEnhanceProteinMetaResult(prefix, str(prediction_root / 'transcript/cnts-super'), str(prediction_root / modality / 'cnts-super'), [str(Path(a['prefix']) / 'model.ckpt') for a in state_args], sampling)

def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def run_multimodal(prefix, *, output_dir, modality='protein', embedding_name='embeddings-hist-merged.pickle', image_name='he.jpg', features='combined', rna_train_name='cnts_train_seed_1.csv', rna_val_name='cnts_val_seed_1.csv', rna_locs_name='locs_RNA.csv', rna_group_name='gene-names-group.txt', rna_radius_name='radius.txt', modality_train_name=None, modality_val_name=None, modality_locs_name=None, modality_group_name=None, epochs=400, n_states=5, batch_size=None, graph_model='gcn', gat_heads=1, device='cuda', n_jobs=1, transcript_loss_weight=1.0, modality_loss_weight=1.0, modality_loss='mse', huber_beta=1.0, val_normalization='separate', sampling='paired', load_saved=False, seed=None, tile_size=None):
    config = dict(locals())
    modality = safe_name(modality)
    stem = 'proteins' if modality == 'protein' else modality
    if modality_group_name is None:
        singular = f'{modality}-names-group.txt'
        plural = f'{stem}-names-group.txt'
        modality_group_name = singular if (Path(prefix) / singular).is_file() else plural
    names = dict(embeddings=embedding_name, image=image_name, radius=rna_radius_name, rna_train=rna_train_name, rna_val=rna_val_name, rna_locs=rna_locs_name, rna_groups=rna_group_name, modality_train=modality_train_name or f'{stem}_train_seed_1.csv', modality_val=modality_val_name or f'{stem}_val_seed_1.csv', modality_locs=modality_locs_name or f'locs_{stem}.csv', modality_groups=modality_group_name)
    paths = {key: input_path(prefix, name) for key, name in names.items()}
    feature_names = parse_feature_names(features)
    embs = load_embeddings(paths['embeddings'], feature_names)
    rna_names, rna_sizes = load_groups(paths['rna_groups'])
    modality_names, modality_sizes = load_groups(paths['modality_groups'])
    cnts_train, cnts_val = load_measurements(paths['rna_train'], paths['rna_val'], rna_names, 'RNA')
    mod_train, mod_val = load_measurements(paths['modality_train'], paths['modality_val'], modality_names, modality)
    locs_rna = load_locs(paths['rna_locs'], cnts_train.index, paths['image'], embs.shape[:2])
    locs_modality = load_locs(paths['modality_locs'], mod_train.index, paths['image'], embs.shape[:2])
    ori_radius = int(read_string(paths['radius']))
    batch_size = max(min(128, len(cnts_train) // 8), 1) if batch_size is None else batch_size
    inputs = {key: {'path': str(path), 'sha256': _digest(path)} for key, path in paths.items()}
    output = Path(output_dir).expanduser().resolve()
    if output == Path(prefix).expanduser().resolve():
        raise ValueError('output_dir must differ from the input directory')
    manifest_path = output / 'multimodal_run.json'
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    if output.exists():
        if not load_saved or not manifest_path.is_file():
            raise FileExistsError('Output already exists; choose a new directory or explicitly --load_saved a recorded run')
        previous = json.loads(manifest_path.read_text())
        if inputs != previous['inputs']:
            raise ValueError('Saved run input files/paths changed; use a new output directory')
        allowed = {'epochs', 'load_saved', 'device', 'n_jobs', 'seed'}
        differences = [k for k, v in config.items() if k not in allowed and previous['configuration'].get(k) != v]
        if differences:
            raise ValueError(f'Saved run configuration differs: {differences}')
        archive = output / ('multimodal_run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.json')
        archive.write_bytes(manifest_path.read_bytes())
    else:
        output.mkdir(parents=True)
    if seed is not None:
        pl.seed_everything(seed, workers=False)
    source = Path(__file__).resolve().parent
    manifest = dict(model_name='spEnhanceProteinMeta', task='multimodal', status='running', created_utc=datetime.now(timezone.utc).isoformat(), configuration=config, inputs=inputs, effective_batch_size=batch_size, feature_keys=feature_names, rna_feature_order=rna_names, modality_feature_order=modality_names, rna_spot_order=cnts_train.index.tolist(), modality_spot_order=mod_train.index.tolist(), rna_grid_locs=locs_rna.tolist(), modality_grid_locs=locs_modality.tolist(), source_sha256={p.name: _digest(p) for p in sorted(source.glob('*.py'))}, python=sys.version, executable=sys.executable, platform=platform.platform(), versions={name: metadata.version(name) for name in ['torch', 'torch-geometric', 'pytorch-lightning', 'numpy', 'pandas', 'scipy']}, sampling_policy=sampling, training_sampling='unchanged paired shuffle' if sampling == 'paired' else 'independent shuffled loaders; shorter restarts until longer finishes', validation_sampling='unchanged paired batches' if sampling == 'paired' else 'each modality exactly once; element-mean loss per modality before weighted aggregation', checkpoint_policy='load_saved restores weights/history; starts fresh Adam, not exact continuation')
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + '\n')
    try:
        result = impute_multimodal(embs, cnts_train, cnts_val, mod_train, mod_val, locs_rna, locs_modality, ori_radius / 16, rna_sizes, modality_sizes, ori_radius, epochs, batch_size, str(output), modality=modality, graph_model=graph_model, gat_heads=gat_heads, transcript_loss_weight=transcript_loss_weight, modality_loss_weight=modality_loss_weight, modality_loss=modality_loss, huber_beta=huber_beta, val_normalization=val_normalization, n_states=n_states, load_saved=load_saved, device=device, n_jobs=n_jobs, sampling=sampling, tile_size=tile_size)
        manifest.update(status='complete', result=asdict(result))
        return result
    except Exception as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + '\n')

def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--modality', default='protein')
    parser.add_argument('--image', dest='image_name', default='he.jpg')
    parser.add_argument('--embedding_name', '--embeddings', default='embeddings-hist-merged.pickle')
    parser.add_argument('--features', default='combined')
    parser.add_argument('--rna_train_name', '--cnts_train_name', '--rna-train', default='cnts_train_seed_1.csv')
    parser.add_argument('--rna_val_name', '--cnts_val_name', '--rna-val', default='cnts_val_seed_1.csv')
    parser.add_argument('--rna_locs_name', '--rna-locations', default='locs_RNA.csv')
    parser.add_argument('--locs_name', help='Shared coordinates for both modalities; use modality-specific location arguments for separate coordinates')
    parser.add_argument('--rna_group_name', '--gene-group-file', '--rna-groups', default='gene-names-group.txt')
    parser.add_argument('--rna_radius_name', '--radius_name', '--radius', default='radius.txt')
    parser.add_argument('--modality_train_name', '--protein_cnts_train_name', '--modality-train', '--protein-train', '--metabolite-train')
    parser.add_argument('--modality_val_name', '--protein_cnts_val_name', '--modality-val', '--protein-val', '--metabolite-val')
    parser.add_argument('--modality_locs_name', '--modality-locations', '--protein-locations', '--metabolite-locations')
    parser.add_argument('--modality_group_name', '--protein-group-file', '--modality-groups')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--n_states', '--n-states', type=int, default=5)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--graph-model', choices=['gcn', 'gat'], default='gcn')
    parser.add_argument('--gat-heads', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--transcript-loss-weight', type=float, default=1.0)
    parser.add_argument('--modality-loss-weight', '--protein-loss-weight', type=float, default=1.0)
    parser.add_argument('--modality-loss', '--protein-loss', choices=['mse', 'huber', 'mean_squared_error', 'smooth_l1'], default='mse')
    parser.add_argument('--huber-beta', type=float, default=1.0)
    parser.add_argument('--val-normalization', choices=['separate', 'train'], default='separate')
    parser.add_argument('--sampling', choices=['paired', 'independent-cycle'], default='paired')
    parser.add_argument('--load_saved', action='store_true')
    parser.add_argument('--seed', type=int, help='Opt-in global seed; default preserves ambient RNG')
    parser.add_argument('--tile-size', type=int, help='Explicit inference patch override; default min(H,W)//20')
    return parser.parse_args(argv)

def main():
    args = vars(get_args())
    shared = args.pop('locs_name')
    if shared:
        if args['modality_locs_name'] and args['modality_locs_name'] != shared:
            raise ValueError('--locs_name conflicts with --modality_locs_name; use the separate coordinate options')
        args['rna_locs_name'] = args['modality_locs_name'] = shared
    args['modality_loss'] = {'mean_squared_error': 'mse', 'smooth_l1': 'huber'}.get(args['modality_loss'], args['modality_loss'])
    result = run_multimodal(**args)
    print(json.dumps(asdict(result), indent=2))
if __name__ == '__main__':
    main()
