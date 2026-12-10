import gc, json, time, sys, subprocess, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from spenhance_rna_atac_data import digest, write, load_prepared

def make_latents(model, x, out, device):
    import torch
    from spenhance_model import build_grid_edge_index, batch_edge_index
    core, halo = (32, 6)
    side = 44
    h, w, c = x.shape
    pad = np.pad(x, ((halo, -h % core + halo), (halo, -w % core + halo), (0, 0)))
    edge = build_grid_edge_index(side, side).to(device)
    maps = {m: np.lib.format.open_memmap(out / (m + '_latent.npy'), mode='w+', dtype='float32', shape=(h, w, 512)) for m in ['rna', 'atac']}
    coords = [(i, j) for i in range(0, h, 32) for j in range(0, w, 32)]
    with torch.inference_mode():
        for start in range(0, len(coords), 4):
            batch = coords[start:start + 4]
            v = torch.tensor(np.stack([pad[i:i + 44, j:j + 44] for i, j in batch]), device=device)
            e = batch_edge_index(edge, len(batch), side * side)
            flat = v.reshape(-1, c)
            pair = {'rna': model.transcript_branch(model.conv2(model.conv1(flat, e), e), e), 'atac': model.protein_branch(model.encode_atac_flat(flat, e, False), e)}
            for mod, z in pair.items():
                z = z.reshape(len(batch), 44, 44, 512)[:, 6:38, 6:38].cpu().numpy()
                for k, (i, j) in enumerate(batch):
                    maps[mod][i:min(i + 32, h), j:min(j + 32, w)] = z[k, :min(32, h - i), :min(32, w - j)]
            if start % 100 == 0:
                print('LATENT', start, len(coords), flush=True)
    for v in maps.values():
        v.flush()

def infer(a):
    import torch
    from spenhance_rna_atac_geometry import geometry, selected_head
    from spenhance_rna_atac import load_model
    from spenhance_multimodal_data import load_embeddings
    torch.set_num_threads(4)
    out = Path(a.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta, arrays, scale = load_prepared(a.prepared)
    f = Path(a.features)
    h = json.loads((f / 'histology_manifest.json').read_text())
    feature_sha = digest(f / 'embeddings-hist-only.pickle')
    if h.get('status') != 'complete' or not h.get('pretrained_extraction') or h.get('input_channels') != ['vit_cls', 'vit_sub', 'uni_his'] or (h['embedding_sha256'] != feature_sha):
        raise ValueError('Verified ViT+UNI histology-only features required')
    m = load_model(a.checkpoint, a.device).eval().requires_grad_(False)
    if [m.rank1, m.rank2] != [32, 32]:
        raise ValueError('Final spEnhanceRnaAtac inference requires direct rank32/32')
    np.testing.assert_array_equal(m.atac_minimum.cpu(), scale.minimum)
    np.testing.assert_array_equal(m.atac_scale.cpu(), scale.scale)
    ld = Path(a.latent_dir) if a.latent_dir else out / 'latents'
    if a.latent_dir:
        s = json.loads((ld / 'latent_status.json').read_text())
        if s['checkpoint_sha256'] != digest(a.checkpoint) or s['embedding_sha256'] != feature_sha:
            raise ValueError('Latent provenance mismatch')
        for mod in ['rna', 'atac']:
            if s.get('latent_sha256', {}).get(mod) != digest(ld / (mod + '_latent.npy')):
                raise ValueError('Verified latent-array hashes required')
    else:
        ld.mkdir()
        x = load_embeddings(f / 'embeddings-hist-only.pickle', ['vit', 'uni']).copy()
        mean = np.nanmean(x, (0, 1))
        std = np.nanstd(x, (0, 1))
        x -= mean
        x /= std + 1e-12
        make_latents(m, x, ld, a.device)
        del x
        gc.collect()
        write(ld / 'latent_status.json', dict(checkpoint_sha256=digest(a.checkpoint), embedding_sha256=feature_sha, encoder='Conditional ATAC rank 32/32 with the RNA encoder unchanged; core 32, halo 6', latent_sha256={mod: digest(ld / (mod + '_latent.npy')) for mod in ['rna', 'atac']}))
    source = np.load(ld / 'rna_latent.npy', mmap_mode='r')
    g, W, protocol = geometry(a.geometry, len(meta['spot_ids']), scale.train_exposure, source.shape[:2])
    del source
    outputs = {}
    parent = g['parent']
    factor = 1 / (scale.train_fraction * g['parent_n_children'][parent])
    for mod in ['rna', 'atac']:
        source = np.load(ld / (mod + '_latent.npy'), mmap_mode='r')
        lt = torch.from_numpy(np.asarray(source).reshape(-1, 512)).to(a.device)
        del source
        gc.collect()
        heads = m.transcript_output if mod == 'rna' else m.protein_output
        minimum = arrays['rna_train'].min(0) if mod == 'rna' else scale.minimum
        span = np.ptp(arrays['rna_train'], axis=0) if mod == 'rna' else scale.scale
        e = np.ones(len(parent)) if mod == 'rna' else scale.train_exposure[parent]
        path = out / (mod + '_hard_T.npy')
        dest = np.lib.format.open_memmap(path, mode='w+', dtype='float64', shape=(len(meta[mod + '_names']), len(parent)))
        offset = 0
        with torch.inference_mode():
            for head in heads:
                for local in range(0, head.linear.out_features, 32):
                    n = min(32, head.linear.out_features - local)
                    lo = offset + local
                    hi = lo + n
                    z = selected_head(head, lt, local, local + n).cpu().numpy()
                    if mod == 'atac':
                        z = np.maximum(z, 0)
                    v = minimum[lo:hi] + span[lo:hi] * z
                    if mod == 'atac':
                        v += m.eps
                    result = W @ v
                    result *= factor[:, None] * e[:, None]
                    dest[lo:hi] = result.T
                offset += head.linear.out_features
        dest.flush()
        outputs[mod] = dict(path=str(path), sha256=digest(path))
        del lt, dest
        gc.collect()
        if a.device == 'cuda':
            torch.cuda.empty_cache()
        print('HARD16', mod, flush=True)
    manifest = dict(status='complete', checkpoint_sha256=digest(a.checkpoint), embedding_sha256=feature_sha, latent_dir=str(ld), latent_sha256={mod: digest(ld / (mod + '_latent.npy')) for mod in ['rna', 'atac']}, outputs=outputs, meaning='Registered 16-micrometer observations for conservative recovery; primary expression outputs use an 8-micrometer grid', RNA_original_decode=True)
    write(out / 'inference_manifest.json', manifest)

def recover(a):
    from spenhance_rna_atac_exposure import recover as existing_recover
    return existing_recover(a)

def run(a):
    out = Path(a.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    entry = Path(__file__).resolve().parent / 'run_final.py'

    def call(stage, args):
        cmd = [sys.executable, '-B', '-u', str(entry), '--modality', 'rna-atac', stage, *args]
        write(out / (stage + '_command.json'), cmd)
        print('PIPELINE_STAGE', stage, flush=True)
        subprocess.run(cmd, check=True)
        if hasattr(os, 'posix_fadvise'):
            for p in out.rglob('*.npy'):
                if p.is_file() and (not p.is_symlink()) and p.resolve().is_relative_to(out):
                    with p.open('rb') as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    checkpoint = a.checkpoint
    validation = a.validation_prediction
    if checkpoint is None:
        args = ['--prepared', a.prepared, '--features', a.features, '--output-dir', str(out / 'model'), '--rna-epochs', str(a.rna_epochs), '--atac-epochs', str(a.atac_epochs), '--batch-size', str(a.batch_size), '--seed', str(a.seed), '--states', str(a.states), '--device', a.device]
        if a.stage_a_checkpoint:
            args += ['--stage-a-checkpoint', a.stage_a_checkpoint, '--stage-a-sha256', a.stage_a_sha256 or '']
        if a.smoke:
            args.append('--smoke')
        call('train', args)
        checkpoint = str(out / 'model/B/best.ckpt')
        validation = str(out / 'model/B/atac_expected_validation.npy')
    if not validation:
        candidate = Path(checkpoint).parent / 'atac_expected_validation.npy'
        validation = str(candidate) if candidate.exists() else None
    args = ['--checkpoint', checkpoint, '--prepared', a.prepared, '--features', a.features, '--geometry', a.geometry, '--output-dir', str(out / 'maps'), '--device', a.device]
    if a.latent_dir:
        args += ['--latent-dir', a.latent_dir]
    call('infer', args)
    args = ['--checkpoint', checkpoint, '--prepared', a.prepared, '--features', a.features, '--geometry', a.geometry, '--hard-maps', str(out / 'maps/atac_hard_T.npy'), '--rna-map', str(out / 'maps/rna_hard_T.npy'), '--output-dir', str(out / 'recovery'), '--lambdas', *[str(v) for v in a.lambdas]]
    if validation:
        args += ['--validation-prediction', validation]
    if a.solver_path:
        args += ['--solver-path', a.solver_path]
    call('recover', args)
    selection = json.loads((out / 'recovery/selected_lambda.json').read_text())
    strength = selection['selected_lambda']
    field = out / 'recovery' / ('exposure_lambda' + str(float(strength)).replace('.', 'p') + '.npy')
    manifest = json.loads((out / 'maps/inference_manifest.json').read_text())
    ld = Path(manifest['latent_dir'])
    cfg = dict(schema='spEnhanceRnaAtac-native8-v1', variant='spEnhanceRnaAtac', no_training=True, prepared=str(Path(a.prepared).resolve()), features=str(Path(a.features).resolve()), geometry=str(Path(a.geometry).resolve()), native_grid=dict(spacing_um=8.0, stride_processed_pixels=16.0, origin_processed_xy=[0.0, 0.0]), experts={})
    for mod in ['rna', 'atac']:
        cfg['experts'][mod] = dict(checkpoint=str(Path(checkpoint).resolve()), latent_dir=str(ld), approved_hard_map=str(out / 'maps' / (mod + '_hard_T.npy')))
    cfg['experts']['atac'].update(exposure_field=str(field), **{'lambda': float(strength)})
    pins = [Path(checkpoint), ld / 'latent_status.json', ld / 'rna_latent.npy', ld / 'atac_latent.npy', field, out / 'maps/rna_hard_T.npy', out / 'maps/atac_hard_T.npy'] + [Path(a.prepared) / n for n in ['prepared.json', 'rna_train.npy', 'rna_val.npy', 'atac_train.npy', 'atac_val.npy', 'atac_scaling.npz', 'locs.csv', 'radius.txt']] + [Path(a.features) / n for n in ['embeddings-hist-only.pickle', 'histology_manifest.json']] + [Path(a.geometry) / n for n in ['geometry.npz', 'weights.npz', 'protocol.json']]
    cfg['sha256'] = {str(p): digest(p) for p in pins}
    write(out / 'native8_config.json', cfg)
    args = ['--config', str(out / 'native8_config.json'), '--output-dir', str(out / 'expression'), '--device', a.device]
    if a.evaluate16:
        args.append('--evaluate16')
    call('native8', args)
    write(out / 'DONE.json', dict(status='complete', variant='spEnhanceRnaAtac', checkpoint=str(Path(checkpoint).resolve()), selected_lambda=strength, primary_outputs=str(out / 'expression/native8'), evaluation16_only=a.evaluate16, teacher=False, stages_in_separate_processes=True, smoke_only=a.smoke if a.checkpoint is None else False))

def add_parsers(sub):
    q = sub.add_parser('infer', help='Conditional full-canvas latents and internal registered hard16; does not bypass ATAC adapters')
    for n in ['checkpoint', 'prepared', 'features', 'geometry', 'output-dir']:
        q.add_argument('--' + n, required=True)
    q.add_argument('--latent-dir')
    q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    q.set_defaults(func=infer)
    q = sub.add_parser('recover', help='Recover ATAC expression with conservation constraints and select the regularization strength using source-spot validation')
    for n in ['checkpoint', 'prepared', 'features', 'geometry', 'hard-maps', 'output-dir']:
        q.add_argument('--' + n, required=True)
    q.add_argument('--rna-map')
    q.add_argument('--validation-prediction')
    q.add_argument('--solver-path')
    q.add_argument('--lambdas', nargs='+', type=float, default=[0.0, 0.1, 1.0, 10.0, 100.0])
    q.set_defaults(func=recover)
    q = sub.add_parser('run', help='Two-stage training or single spEnhanceRnaAtac checkpoint -> conditional inference -> own recovery -> primary native8')
    for n in ['prepared', 'features', 'geometry', 'output-dir']:
        q.add_argument('--' + n, required=True)
    q.add_argument('--checkpoint')
    q.add_argument('--validation-prediction')
    q.add_argument('--latent-dir')
    q.add_argument('--stage-a-checkpoint')
    q.add_argument('--stage-a-sha256')
    q.add_argument('--rna-epochs', type=int, default=250)
    q.add_argument('--atac-epochs', type=int, default=300)
    q.add_argument('--batch-size', type=int, default=128)
    q.add_argument('--seed', type=int, default=11)
    q.add_argument('--states', type=int, default=1)
    q.add_argument('--smoke', action='store_true')
    q.add_argument('--solver-path')
    q.add_argument('--lambdas', nargs='+', type=float, default=[0.0, 0.1, 1.0, 10.0, 100.0])
    q.add_argument('--evaluate16', action='store_true')
    q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    q.set_defaults(func=run)
