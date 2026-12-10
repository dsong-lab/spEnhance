from pathlib import Path
import json, random, time, resource
import numpy as np, torch, pytorch_lightning as pl
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from spenhance_isoform_data import digest, write, load_cache
from spenhance_isoform_model import spEnhanceIsoform, spEnhanceGeneStage, state_hash
from spenhance_isoform_gene import spEnhanceGeneDataset
from spenhance_isoform_metrics import measure, gene_sum

def seed(value=1):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)

def sources():
    root = Path(__file__).parent
    return {p.name: digest(p) for p in sorted(root.glob('spenhance_isoform*.py')) + [root / n for n in ['spenhance_model.py', 'spenhance_data.py', 'utils.py']]}

def metadata_for_checkpoint(meta):
    keys = ['names', 'groups', 'group_sizes', 'parents', 'parent_index', 'radius', 'mask_size', 'features', 'feature_type', 'shape', 'mapping_policy']
    return {k: meta[k] for k in keys if k in meta}

def load_model(path, device='cpu'):
    c = torch.load(path, map_location='cpu', weights_only=False)
    if c.get('model_kind') not in [None, 'spEnhanceIsoform']:
        raise ValueError('Expected spEnhanceIsoform checkpoint')
    m = spEnhanceIsoform(**c['hyper_parameters'])
    m.load_state_dict(c['state_dict'], strict=True)
    return (m.to(device), c)

def bundle_checkpoint(source, destination, metadata):
    from spenhance_isoform_data import validate_meta
    validate_meta(metadata)
    m, c = load_model(source)
    if m.parents.cpu().tolist() != metadata['parent_index'] or [h.linear.out_features for h in m.output] != metadata['group_sizes'] or m.gene.ori_radius != metadata['radius']:
        raise ValueError('Checkpoint/feature metadata mismatch')
    c = {k: v for k, v in c.items() if k in ['state_dict', 'hyper_parameters', 'pytorch-lightning_version', 'epoch', 'global_step', 'spenhance_calibration']}
    c.update(model_kind='spEnhanceIsoform', isoform_metadata=metadata_for_checkpoint(metadata), source_checkpoint_sha256=digest(source), source_code_sha256=sources(), description='Shared2 GCN + private gene/usage GCN; Poisson then frozen-G MSE+.001JS')
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(c, dest)
    return dict(checkpoint_sha256=digest(dest), source_checkpoint_sha256=c['source_checkpoint_sha256'])

def train_stage(a, stage):
    seed(a.seed)
    pl.seed_everything(a.seed, workers=True)
    meta, x, tr, va = load_cache(a.cache)
    out = Path(a.output_dir) / 'stages' / stage
    out.mkdir(parents=True, exist_ok=True)
    ng = len(meta['parents'])
    parents = np.array(meta['parent_index'])
    gt = np.stack([tr[:, parents == g].sum(1) for g in range(ng)], 1)
    gv = np.stack([va[:, parents == g].sum(1) for g in range(ng)], 1)
    gs = np.maximum(gt.max(0), 1)
    scale = np.maximum(tr.max(0), 1)
    kw = dict(lr=a.lr, num_features=x.shape[-1], num_genes=[ng], ori_radius=meta['radius'], scale=gs.tolist(), parent_index=list(range(ng)), gene_scale=gs.tolist(), graph_model='gcn')
    if stage == 'gene':
        m = spEnhanceGeneStage(objective='poisson', **kw)
        ty, vy = (gt, gv)
        monitor = 'val_poisson'
        frozen = None
        gene_checkpoint = None
        epochs = a.gene_epochs
    else:
        m = spEnhanceIsoform(kw, meta['group_sizes'], meta['parent_index'], scale.tolist(), lr=a.lr)
        gene_checkpoint = Path(a.output_dir) / 'stages/gene/selected.ckpt'
        if not gene_checkpoint.is_file():
            raise FileNotFoundError('Train the gene stage first: ' + str(gene_checkpoint))
        m.initialize_gene(torch.load(gene_checkpoint, map_location='cpu', weights_only=False)['state_dict'])
        ty, vy = (tr, va)
        monitor = 'val_mse'
        frozen = state_hash(m.gene)
        epochs = a.usage_epochs
    m._isoform_metadata = metadata_for_checkpoint(meta)
    config = dict(stage=stage, epochs=epochs, batch_size=a.batch_size, seed=a.seed, n_states=1, device=a.device, source_sha256=sources(), cache_manifest_sha256=digest(Path(a.cache) / 'SHA256.json'), model_kwargs=kw, selection=monitor, loss='Poisson' if stage == 'gene' else 'normalized isoform expression MSE + .001 depth-weighted JS', gene_checkpoint_sha256=digest(gene_checkpoint) if gene_checkpoint else None, truth_read=False)
    if (out / 'config.json').exists():
        if json.load(open(out / 'config.json')) != config:
            raise ValueError('Resume configuration, sources or inputs changed')
    else:
        write(out / 'config.json', config)
    if (out / 'COMPLETE').exists():
        if digest(out / 'selected.ckpt') != json.load(open(out / 'result.json'))['selected_sha256']:
            raise ValueError('Completed checkpoint changed')
        print('Verified complete stage', stage, flush=True)
        return
    train = DataLoader(spEnhanceGeneDataset(x, ty), batch_size=a.batch_size, shuffle=True, generator=torch.Generator().manual_seed(a.seed))
    val = DataLoader(spEnhanceGeneDataset(x, vy), batch_size=a.batch_size, generator=torch.Generator().manual_seed(a.seed + 1))

    class Audit(pl.Callback):

        def on_fit_start(self, t, model):
            pending = getattr(model, '_pending_rng', None)
            if pending and pending.get('loader') is not None:
                train.generator.set_state(pending['loader'].cpu())

        def on_validation_epoch_end(self, t, model):
            if frozen and (not t.sanity_checking) and (state_hash(model.gene) != frozen):
                raise RuntimeError('Frozen shared/gene parameters changed')
    ck = ModelCheckpoint(dirpath=out, filename='selected', monitor=monitor, mode='min', save_top_k=1, save_last=True, enable_version_counter=False)
    callbacks = [ck, Audit()]
    if stage == 'usage':
        callbacks.append(ModelCheckpoint(dirpath=out / 'js_diagnostic', filename='best_js', monitor='val_js', mode='min', save_top_k=1, enable_version_counter=False))
    trainer = pl.Trainer(max_epochs=epochs, accelerator='gpu' if a.device.startswith('cuda') else 'cpu', devices=1, callbacks=callbacks, logger=CSVLogger(out / 'logs', name='metrics'), deterministic=True, enable_progress_bar=False, num_sanity_val_steps=0, log_every_n_steps=50)
    if a.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.time()
    last = out / 'last.ckpt'
    trainer.fit(m, train, val, ckpt_path=str(last) if last.exists() else None)
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    assert trainer.current_epoch == epochs and trainer.global_step == epochs * ((len(ty) + a.batch_size - 1) // a.batch_size)
    if frozen:
        assert state_hash(m.gene) == frozen
    selected = torch.load(out / 'selected.ckpt', map_location='cpu', weights_only=False)
    write(out / 'result.json', dict(epochs=epochs, global_step=trainer.global_step, selected_epoch=selected['epoch'] + 1, selected_sha256=digest(out / 'selected.ckpt'), frozen_gene_sha256=frozen, seconds=time.time() - start, peak_gpu_allocated=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None, cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if __import__('sys').platform == 'darwin' else 1024), truth_read=False))
    (out / 'COMPLETE').write_text('complete\n')

def train(a):
    out = Path(a.output_dir)
    if out.exists() and (not a.resume):
        raise FileExistsError('Training output exists; use --resume only for this run')
    out.mkdir(parents=True, exist_ok=True)
    for s in ['gene', 'usage'] if a.stage == 'both' else [a.stage]:
        train_stage(a, s)

@torch.no_grad()
def predict_spots(m, x, device, batch_size, return_usage=False):
    m.to(device).eval()
    pred = []
    usage = []
    for start in range(0, len(x), batch_size):
        z = torch.tensor(np.array(x[start:start + batch_size], copy=True), dtype=torch.float32, device=device)
        iso, _, pi = m.nodes(z)
        pred.append(iso[:, m.mask].mean(1).cpu().numpy())
        if return_usage:
            usage.append(pi[:, m.mask].mean(1).cpu().numpy())
    return (np.concatenate(pred), np.concatenate(usage)) if return_usage else np.concatenate(pred)

def calibrate(a):
    seed(a.seed)
    meta, x, tr, va = load_cache(a.cache)
    out = Path(a.output_dir)
    config = dict(source_checkpoint_sha256=digest(a.checkpoint), cache_manifest_sha256=digest(Path(a.cache) / 'SHA256.json'), source_sha256=sources(), batch_size=a.batch_size, calibration_epochs=a.calibration_epochs, seed=a.seed, device=a.device)
    if out.exists():
        if not getattr(a, 'resume', False) or not (out / 'config.json').exists():
            raise FileExistsError('New calibration output required, or --resume for this calibration')
        if json.load(open(out / 'config.json')) != config:
            raise ValueError('Calibration resume inputs/source/config changed')
        if (out / 'COMPLETE').exists():
            if digest(out / 'inference.ckpt') != json.load(open(out / 'FROZEN.json'))['checkpoint_sha256']:
                raise ValueError('Completed calibration changed')
            return
    else:
        out.mkdir(parents=True)
    write(out / 'config.json', config)
    m, c = load_model(a.checkpoint)
    if 'spenhance_calibration' in c or torch.count_nonzero(m.offset).item():
        raise ValueError('Calibration requires an uncalibrated usage checkpoint; do not calibrate inference.ckpt again')
    from spenhance_isoform_inference import compatible
    compatible(m, meta, c)
    iso, usage = predict_spots(m, x, a.device, a.batch_size, True)
    parents = np.array(meta['parent_index'])
    ng = len(meta['parents'])
    scale = m.scale.cpu().numpy()
    a0 = measure(iso, va, parents, scale, ng, usage)
    mu = gene_sum(iso, parents, ng)
    M = torch.tensor(mu, dtype=torch.float64, device=a.device)
    Y = torch.tensor(gene_sum(tr, parents, ng), dtype=torch.float64, device=a.device)
    candidates = {}
    selections = {}
    history = []
    for stage in ['global', 'per_gene']:
        seed(a.seed)
        initial = candidates.get('global', np.ones(ng))
        aa = torch.nn.Parameter(torch.tensor(float(np.log(initial).mean()), dtype=torch.float64, device=a.device))
        bb = torch.nn.Parameter(torch.zeros(ng, dtype=torch.float64, device=a.device), requires_grad=stage == 'per_gene')
        opt = torch.optim.Adam([aa] + ([bb] if stage == 'per_gene' else []), lr=0.001)
        gen = torch.Generator().manual_seed(a.seed)
        best = a0['gene']
        factor = np.ones(ng)
        selection = dict(epoch=0, fallback=True, metrics=a0)
        for ep in range(a.calibration_epochs):
            perm = torch.randperm(len(tr), generator=gen)
            total = 0.0
            for start in range(0, len(tr), a.batch_size):
                ix = perm[start:start + a.batch_size].to(a.device)
                f = (aa + bb).exp()
                pr = M[ix] * f
                loss = (pr - Y[ix] * pr.clamp_min(1e-08).log()).mean() + (0.005 * bb.square().mean() if stage == 'per_gene' else 0.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                assert all((torch.isfinite(p.grad).all() for g in opt.param_groups for p in g['params']))
                opt.step()
                total += float(loss.detach()) * len(ix)
            candidate = (aa + bb).exp().detach().cpu().numpy()
            z = measure(iso * candidate[parents], va, parents, scale, ng, usage)
            assert abs(z['js'] - a0['js']) < 1e-08
            feasible = z['abundance_bias'] <= a0['abundance_bias'] + 1e-12 and all((np.isfinite(z[k]) for k in ['gene', 'gene_mse', 'js', 'mse']))
            history.append(dict(stage=stage, epoch=ep + 1, train_objective=total / len(tr), feasible=bool(feasible), **z))
            if feasible and z['gene'] < best - 1e-10:
                best = z['gene']
                factor = candidate.copy()
                selection = dict(epoch=ep + 1, fallback=False, metrics=z)
        candidates[stage] = factor
        selections[stage] = selection
    accepted = [s for s in candidates if not selections[s]['fallback']]
    chosen = min(accepted, key=lambda s: selections[s]['metrics']['gene']) if accepted else 'none'
    factors = candidates[chosen] if accepted else np.ones(ng)
    np.save(out / 'factors.npy', factors)
    write(out / 'history.json', history)
    m.offset.copy_(torch.tensor(np.log(factors), dtype=torch.float32, device=m.device))
    actual = predict_spots(m, x, a.device, a.batch_size)
    z = measure(actual, va, parents, scale, ng, usage)
    assert np.allclose(actual, iso * factors[parents], rtol=5e-05, atol=1e-05)
    assert abs(z['js'] - a0['js']) < 1e-08
    c['state_dict']['offset'] = m.offset.cpu()
    c['model_kind'] = 'spEnhanceIsoform'
    c['isoform_metadata'] = metadata_for_checkpoint(meta)
    c['spenhance_calibration'] = dict(source_sha256=digest(a.checkpoint), chosen=chosen, training_resume='Resume stages/usage/last.ckpt, never calibrated inference.ckpt')
    torch.save(c, out / 'inference.ckpt')
    write(out / 'FROZEN.json', dict(checkpoint_sha256=digest(out / 'inference.ckpt'), source_sha256=digest(a.checkpoint), chosen=chosen, selections=selections, uncalibrated_validation=a0, actual_forward_validation=z, calibration_epochs=a.calibration_epochs, seed=a.seed, batch_size=a.batch_size, source_code_sha256=sources(), truth_read=False))
    (out / 'COMPLETE').write_text('complete\n')
