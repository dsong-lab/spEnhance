import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import argparse, json, sys, hashlib, gc

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def write(path, value):
    p = Path(path)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, help='Explicit immutable data/experts/cache hash contract')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--evaluate16', action='store_true', help='Also export registered 16-micrometer observation maps to evaluation16/')
    a = p.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import numpy as np, torch
    from spenhance_rna_atac_data import load_prepared, execution_stamp
    from spenhance_rna_atac import load_model
    from spenhance_rna_atac_geometry import geometry, selected_head
    from spenhance_multimodal_data import load_embeddings
    from spenhance_rna_atac_grid import fields
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    if cfg['schema'] != 'spEnhanceRnaAtac-native8-v1' or cfg['no_training'] is not True:
        raise ValueError('Unsupported native export schema')
    assert set(cfg['experts']) == {'rna', 'atac'}
    if Path(cfg['experts']['rna']['checkpoint']).resolve() != Path(cfg['experts']['atac']['checkpoint']).resolve():
        raise ValueError('Both outputs require the same spEnhanceRnaAtac checkpoint')
    for path, expected in cfg['sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input SHA256 mismatch: ' + path)
    meta, arrays, scale = load_prepared(cfg['prepared'])
    g, W, protocol = geometry(cfg['geometry'], len(meta['spot_ids']), scale.train_exposure)
    hist = Path(cfg['features'])
    hist_sha = sha(hist / 'embeddings-hist-only.pickle')
    hp = json.loads((hist / 'histology_manifest.json').read_text())
    assert hp['status'] == 'complete' and hp['pretrained_extraction'] and (hp['input_channels'] == ['vit_cls', 'vit_sub', 'uni_his']) and (hp['embedding_sha256'] == hist_sha)
    write(out / 'config_frozen.json', cfg)
    checks = {}
    decoded = {}
    feature = None
    native = out / 'native8'
    native.mkdir()
    evaldir = out / 'evaluation16'
    if a.evaluate16:
        evaldir.mkdir()
    u = np.load(cfg['experts']['atac']['exposure_field'])
    grid = cfg.get('native_grid', {'spacing_um': 8.0, 'stride_processed_pixels': 16.0, 'origin_processed_xy': [0.0, 0.0]})
    grid_shape = None
    valid8 = None
    u8 = None
    native_outputs = []
    audits = {}
    for mod in ['rna', 'atac']:
        expert = cfg['experts'][mod]
        ckpt = Path(expert['checkpoint'])
        model = load_model(ckpt, a.device).eval()
        model.requires_grad_(False)
        assert model.graph_model == 'gcn'
        np.testing.assert_array_equal(model.atac_minimum.cpu().numpy(), scale.minimum)
        np.testing.assert_array_equal(model.atac_scale.cpu().numpy(), scale.scale)
        if sum((h.linear.out_features for h in (model.transcript_output if mod == 'rna' else model.protein_output))) != len(meta[mod + '_names']):
            raise ValueError('Expert head order/size mismatch')
        ld = Path(expert['latent_dir'])
        status = json.loads((ld / 'latent_status.json').read_text())
        if status['checkpoint_sha256'] != sha(ckpt) or status.get('embedding_sha256') != hist_sha:
            raise ValueError('Latent provenance mismatch')
        if str(ld / (mod + '_latent.npy')) not in cfg['sha256']:
            raise ValueError('Pinned latent hash required')
        source = np.load(ld / (mod + '_latent.npy'), mmap_mode='r')
        assert W.shape[1] == source.shape[0] * source.shape[1]
        if grid_shape is None:
            grid_shape = source.shape[:2]
            xy8, valid8, u8 = fields(g, protocol, grid_shape, u, grid)
            for name, array in [('xy_processed.npy', xy8), ('valid_mask.npy', valid8), ('atac_exposure.npy', u8)]:
                np.save(native / name, array)
                native_outputs.append(native / name)
            del xy8
        else:
            assert grid_shape == source.shape[:2]
        lt = torch.tensor(source.reshape(-1, 512), device=a.device)
        heads = model.transcript_output if mod == 'rna' else model.protein_output
        minimum = arrays['rna_train'].min(0) if mod == 'rna' else scale.minimum
        span = np.ptp(arrays['rna_train'], axis=0) if mod == 'rna' else scale.scale
        parent = g['parent']
        factor = 1 / (scale.train_fraction * g['parent_n_children'][parent])
        exposure = np.ones(len(parent)) if mod == 'rna' else scale.train_exposure[parent]
        dest = evaldir / ('rna_T.npy' if mod == 'rna' else 'atac_hard_T.npy')
        pred = np.lib.format.open_memmap(dest, mode='w+', dtype='float64', shape=(len(meta[mod + '_names']), len(parent))) if a.evaluate16 else None
        offset = 0
        trainpath = native / (mod + '_train_signal.npy')
        fullpath = native / (mod + '_expression.npy')
        train8 = np.lib.format.open_memmap(trainpath, mode='w+', dtype='float32', shape=(len(meta[mod + '_names']), *grid_shape))
        full8 = np.lib.format.open_memmap(fullpath, mode='w+', dtype='float32', shape=train8.shape)
        native_outputs += [trainpath, fullpath]
        max_restore_error = 0.0
        q = float(scale.train_fraction)
        assert 0 < q < 1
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
                        v += model.eps
                    values = v.T.reshape(n, *grid_shape)
                    train8[lo:hi] = values
                    restored = values / q
                    if mod == 'atac':
                        restored = restored * u8[None]
                    else:
                        restored = restored.copy()
                        restored[:, ~valid8] = np.nan
                    full8[lo:hi] = restored
                    stored = np.asarray(full8[lo:hi])[:, valid8].astype(float)
                    expected = values[:, valid8].astype(float) / q
                    if mod == 'atac':
                        expected *= u8[valid8][None]
                    rel = float(np.max(np.abs(stored - expected) / np.maximum(np.abs(expected), 1e-12)))
                    max_restore_error = max(max_restore_error, rel)
                    assert rel < 3e-06
                    if a.evaluate16:
                        saved = np.asarray(train8[lo:hi]).reshape(n, -1).T
                        np.testing.assert_array_equal(saved, v)
                        block = W @ saved
                        block *= factor[:, None] * exposure[:, None]
                        pred[lo:hi] = block.T
                offset += head.linear.out_features
        train8.flush()
        full8.flush()
        audits[mod] = {'q': q, 'q_inverse_applications': 1, 'exposure_applications': 1 if mod == 'atac' else 0, 'restoration_max_relative_roundoff': max_restore_error, 'unit': 'full-depth64um-spot-equivalent expression intensity evaluated on8um grid; NOT molecules per8um bin'}
        maxdiff = None
        exact = None
        if a.evaluate16:
            pred.flush()
            maxdiff = 0.0
            exact = True
            reference = np.load(expert['approved_hard_map'], mmap_mode='r')
            assert reference.shape == pred.shape
            for lo in range(0, len(pred), 16):
                b = np.asarray(pred[lo:lo + 16])
                r = np.asarray(reference[lo:lo + 16])
                exact = exact and np.array_equal(b, r)
                maxdiff = max(maxdiff, float(np.max(np.abs(b - r))))
                if mod == 'rna':
                    np.testing.assert_array_equal(b, r)
                else:
                    np.testing.assert_allclose(b, r, rtol=3e-06, atol=3e-06)
            decoded[mod] = str(dest)
        checks[mod] = {'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'native8_shape': [len(meta[mod + '_names']), *grid_shape], 'evaluation16_redecoded_bitwise_equal': exact, 'evaluation16_max_abs_difference': maxdiff}
        del pred, train8, full8, model, lt, source
        gc.collect()
        torch.cuda.empty_cache()
        print('DECODED_NATIVE8', mod, checks[mod], flush=True)
    e = cfg['experts']['atac']
    u = np.load(e['exposure_field'])
    hard = scale.train_exposure[g['parent']].astype(float)
    assert u.shape == hard.shape and np.isfinite(u).all() and (u > 0).all()
    ratio = u / hard
    eval_outputs = []
    if a.evaluate16:
        raw = np.load(decoded['atac'], mmap_mode='r')
        dest = evaldir / 'atac_T.npy'
        corrected = np.lib.format.open_memmap(dest, mode='w+', dtype='float64', shape=raw.shape)
        before = np.zeros(len(hard))
        after = np.zeros(len(hard))
        for lo in range(0, len(raw), 32):
            b = np.asarray(raw[lo:lo + 32])
            v = b * ratio
            corrected[lo:lo + 32] = v
            before += b.sum(0)
            after += v.sum(0)
        corrected.flush()
        before64 = np.bincount(g['parent'], weights=before, minlength=len(meta['spot_ids']))
        after64 = np.bincount(g['parent'], weights=after, minlength=len(meta['spot_ids']))
        mass_error = float(np.max(np.abs(after64 / before64 - 1)))
        assert mass_error < 1e-07
        checks['atac']['native16_parent_total_max_relative_error'] = mass_error
        eval_outputs = [evaldir / n for n in ['rna_T.npy', 'atac_hard_T.npy', 'atac_T.npy']]
    checks['atac']['conservative_lambda'] = e['lambda']
    metadata = {'spacing_um': 8.0, 'axis': 'feature,y,x', 'shape': list(grid_shape), 'feature_order': {'rna': meta['rna_names'], 'atac': meta['atac_names']}, 'valid_mask': 'valid_mask.npy; outside registered observed footprint is NaN in final expression', 'grid': grid, 'RNA': 'train_signal/q', 'ATAC': 'train_rate/q multiplied once by the positive interpolated exposure field', 'exposure_transport': 'registered bilinear interpolation of frozen16um u, normalized over observed neighbors; no refitting', 'conservation_scope': 'Conservation constraints apply to source-spot disks and 16-micrometer parent sums; 8-micrometer parent totals are not constrained', 'evaluation16': 'Optional registered observation operator applied to TRAIN signals; distinct from 2x2 sums of native 8-micrometer intensities', 'audit': audits}
    write(native / 'metadata.json', metadata)
    native_outputs.append(native / 'metadata.json')
    write(out / 'scale_audit.json', audits)
    for path, expected in cfg['sha256'].items():
        assert sha(path) == expected, 'Source changed during inference: ' + path
    manifest = {'status': 'complete', 'variant': cfg['variant'], 'output_contract': 'native8-v2', 'no_training': True, 'checks': checks, 'scale_audit': audits, 'primary_outputs': 'native8/rna_expression.npy and native8/atac_expression.npy', 'evaluation16_only': a.evaluate16, 'prepared': cfg['prepared'], 'geometry': cfg['geometry'], 'config_sha256': sha(a.config), 'entry_sha256': sha(__file__), 'native_helper_sha256': sha(Path(__file__).with_name('spenhance_rna_atac_grid.py')), 'outputs': {str(p): sha(p) for p in native_outputs + eval_outputs}, 'sources_unchanged': True, 'execution': execution_stamp()}
    write(out / 'DONE.json', manifest)
    print('spEnhanceRnaAtac native export COMPLETE', cfg['variant'], flush=True)
if __name__ == '__main__':
    main()
