import argparse, contextlib, gc, hashlib, json, os, random, runpy, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from spenhance_rna_atac_data import build, digest, write, load_prepared, check_prepared_profile, execution_stamp
ROOT = Path(__file__).resolve().parent

def protected(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith(('adapters.', 'protein_branch.', 'protein_output.')):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def configure(model, stage):
    for name, p in model.named_parameters():
        p.grad = None
        atac = name.startswith(('adapters.', 'protein_branch.', 'protein_output.'))
        p.requires_grad_(atac if stage == 'B' else not atac)
    return [p for p in model.parameters() if p.requires_grad]

def load_model(path, device='cpu'):
    import torch
    from spenhance_rna_atac_model import spEnhanceRnaAtac
    c = torch.load(path, map_location='cpu', weights_only=False)
    hp = c['hyper_parameters']
    if 'rank1' not in hp or 'rank2' not in hp:
        raise ValueError('Expected spEnhanceRnaAtac checkpoint metadata')
    m = spEnhanceRnaAtac(**hp)
    m.load_state_dict(c['state_dict'], strict=True)
    return m.to(device)

def rna_nodes(m, x):
    import torch
    z, e, b, n = m._encode_shared(x)
    z = m.transcript_branch(z, e)
    return torch.cat([h(z) for h in m.transcript_output], -1).reshape(b, n, -1)

def move(batch, device):
    x, r, a = batch
    return (x.to(device), r.to(device), {k: v.to(device) for k, v in a.items()})

def validate(m, loader, mask, stage, reference=None, dest=None):
    import torch
    m.eval()
    total = 0.0
    seen = 0
    rn = []
    at = []
    with torch.inference_mode():
        for batch in loader:
            x, r, a = move(batch, m.device)
            pr = rna_nodes(m, x)[:, mask].mean(1)
            if reference is not None:
                assert torch.equal(pr, rna_nodes(reference, x)[:, mask].mean(1))
            if stage == 'A':
                loss = ((pr - r) ** 2).mean()
            else:
                pa = m.atac_nodes(x, dropout=False)[:, mask].mean(1)
                loss = m.atac_objective(pa, a)
                if dest is not None:
                    at.append(m.expected_counts(pa, a['exposure']).cpu().numpy())
            assert torch.isfinite(loss)
            total += float(loss) * len(x)
            seen += len(x)
            if dest is not None:
                rn.append(pr.cpu().numpy())
    if dest is not None:
        np.save(dest / 'rna_validation_normalized.npy', np.concatenate(rn))
        if at:
            np.save(dest / 'atac_expected_validation.npy', np.concatenate(at))
    return dict(validation=total / seen, spots=seen, RNA_bitwise_equal=True if reference is not None else None, RNA_max_abs_difference=0.0 if reference is not None else None)

def train_step(m, batch, mask, stage, opt):
    import torch
    m.train()
    x, r, a = move(batch, m.device)
    opt.zero_grad(set_to_none=True)
    loss = ((rna_nodes(m, x)[:, mask].mean(1) - r) ** 2).mean() if stage == 'A' else m.atac_objective(m.atac_nodes(x)[:, mask].mean(1), a)
    assert torch.isfinite(loss)
    loss.backward()
    assert all((p.grad is None for p in m.parameters() if not p.requires_grad))
    assert all((p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad))
    opt.step()
    return (float(loss.detach()), len(x))

def new_stage_b(a_model):
    from spenhance_rna_atac_model import spEnhanceRnaAtac
    import torch
    c = a_model.state_dict()
    assert all((torch.count_nonzero(v) == 0 for n, v in c.items() if n.startswith('adapters.') and n.endswith('.B')))
    hp = dict(a_model.hparams)
    hp.update(rank1=32, rank2=32)
    m = spEnhanceRnaAtac(**hp)
    missing, unexpected = m.load_state_dict({n: v for n, v in c.items() if not n.startswith('adapters.')}, strict=False)
    assert not unexpected and set(missing) == {n for n in m.state_dict() if n.startswith('adapters.')}
    return m

def save(m, path, stage, epoch, opt, scheduler, generator, history, selection):
    import torch, pytorch_lightning as pl
    torch.save(dict(state_dict=m.state_dict(), hyper_parameters=dict(m.hparams), **{'pytorch-lightning_version': pl.__version__}, model_kind='spEnhanceRnaAtac', training_stage=stage, stage_epoch=epoch, optimizer_state_dict=opt.state_dict(), scheduler_state_dict=scheduler.state_dict() if scheduler else None, torch_rng_state=torch.get_rng_state(), cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], numpy_rng_state=np.random.get_state(), python_rng_state=random.getstate(), data_generator_state=generator.get_state(), history=history, selection_state=selection), path)

def train(a):
    import torch, pytorch_lightning as pl, pandas as pd
    from torch.utils.data import DataLoader, Subset
    from spenhance_rna_atac_model import spEnhanceRnaAtac
    if a.states != 1 or a.batch_size < 1 or min(a.rna_epochs, a.atac_epochs) < 1:
        raise ValueError('One state and positive budgets/batch required')
    if a.stage_a_checkpoint and (not a.stage_a_sha256 or digest(a.stage_a_checkpoint) != a.stage_a_sha256):
        raise ValueError('Stage A reuse requires matching explicit --stage-a-sha256')
    out = Path(a.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    pl.seed_everything(a.seed, workers=False)
    tr, va, kw, scale, meta, arrays = build(a.prepared, a.features)
    check_prepared_profile(meta)
    kw.update(atac_loss='poisson_bce', detection_weight=0.1)
    mask = torch.as_tensor(np.asarray(va.rna.mask, bool).ravel(), device=a.device)
    if a.smoke:
        tr = Subset(tr, range(min(32, len(tr))))
        va = Subset(va, range(min(32, len(va))))
    val = DataLoader(va, batch_size=a.batch_size, shuffle=False, num_workers=0)
    source = [Path(a.prepared) / 'prepared.json', Path(a.features) / 'histology_manifest.json', Path(a.features) / 'embeddings-hist-only.pickle']
    if a.stage_a_checkpoint:
        source.append(Path(a.stage_a_checkpoint))
    record = dict(status='running', variant='spEnhanceRnaAtac', prepared=str(Path(a.prepared).resolve()), features=str(Path(a.features).resolve()), source_sha256={str(p): digest(p) for p in source}, RNA='MSE with separate TRAIN/VAL normalization', ATAC='Poisson+0.1tiedBCE', rank_B=[32, 32], seed=a.seed, batch=a.batch_size, states=1, rna_epochs=a.rna_epochs, atac_epochs_max=a.atac_epochs, smoke_only=a.smoke, teacher=False, stage_A_reused=a.stage_a_checkpoint, execution=execution_stamp())
    write(out / 'training_manifest.json', record)
    m = load_model(a.stage_a_checkpoint, a.device) if a.stage_a_checkpoint else spEnhanceRnaAtac(rank1=16, rank2=32, **kw).to(a.device)
    np.testing.assert_array_equal(m.atac_minimum.cpu(), scale.minimum)
    np.testing.assert_array_equal(m.atac_scale.cpu(), scale.scale)
    if sum(m.hparams.num_transcript_genes) != len(meta['rna_names']) or sum(m.hparams.num_atac_targets) != len(meta['atac_names']):
        raise ValueError('Checkpoint head sizes differ from prepared data')
    anchor = None
    stages = ['B'] if a.stage_a_checkpoint else ['A', 'B']
    for stage in stages:
        d = out / stage
        d.mkdir()
        epochs = a.rna_epochs if stage == 'A' else a.atac_epochs
        if stage == 'B':
            anchor = m.eval().requires_grad_(False)
            pl.seed_everything(a.seed, workers=False)
            m = new_stage_b(anchor).to(a.device)
            assert protected(m) == protected(anchor)
        params = configure(m, stage)
        opt = torch.optim.Adam(params, lr=0.0001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15, threshold=0.001, threshold_mode='rel', min_lr=1e-06) if stage == 'B' else None
        initial = validate(m, val, mask, stage, anchor if stage == 'B' else None)
        best = significant = initial['validation']
        best_epoch = 0
        bad = 0
        if scheduler:
            scheduler.step(best)
        generator = torch.Generator().manual_seed(a.seed)
        loader = DataLoader(tr, batch_size=a.batch_size, shuffle=True, generator=generator, num_workers=0)
        if stage == 'B':
            pl.seed_everything(a.seed, workers=False)
        history = [dict(epoch=0, train_loss=None, val_loss=best, lr_used=0.0001, lr_next=0.0001, seconds=0.0)]
        save(m, d / 'best.ckpt', stage, 0, opt, scheduler, generator, history, dict(best=best, best_epoch=0, significant=significant, bad=bad))
        frozen = protected(m)
        for epoch in range(1, epochs + 1):
            start = time.time()
            total = 0.0
            seen = 0
            lr = opt.param_groups[0]['lr']
            for batch in loader:
                v, n = train_step(m, batch, mask, stage, opt)
                total += v * n
                seen += n
            if stage == 'B':
                assert protected(m) == frozen
            score = validate(m, val, mask, stage)
            v = score['validation']
            chosen = v < best
            if chosen:
                best = v
                best_epoch = epoch
            if stage == 'B':
                if v < significant * (1 - 0.001):
                    significant = v
                    bad = 0
                else:
                    bad += 1
                scheduler.step(v)
            history.append(dict(epoch=epoch, train_loss=total / seen, val_loss=v, lr_used=lr, lr_next=opt.param_groups[0]['lr'], seconds=time.time() - start, selected=chosen, no_significant_improvement_epochs=bad))
            selection = dict(best=best, best_epoch=best_epoch, significant=significant, bad=bad)
            if chosen:
                save(m, d / 'best.ckpt', stage, epoch, opt, scheduler, generator, history, selection)
            save(m, d / 'last.ckpt', stage, epoch, opt, scheduler, generator, history, selection)
            pd.DataFrame(history).to_csv(d / 'loss_history.csv', index=False)
            write(out / 'status.json', dict(status='training', stage=stage, epoch=epoch, best_epoch=best_epoch, validation=v, RNA_protected_hash_unchanged=True if stage == 'B' else None))
            print('EPOCH', stage, epoch, v, flush=True)
            if stage == 'B' and bad >= 40:
                break
        del opt, params, scheduler, m
        gc.collect()
        if a.device == 'cuda':
            torch.cuda.empty_cache()
        m = load_model(d / 'best.ckpt', a.device).eval()
        proof = validate(m, val, mask, stage, anchor if stage == 'B' else None, d)
        np.testing.assert_allclose(proof['validation'], best, rtol=1e-07)
        if stage == 'B':
            assert protected(m) == frozen and proof['RNA_bitwise_equal']
        write(d / 'DONE.json', dict(status='complete', stage=stage, epochs_run=epoch, selected_epoch=best_epoch, early_stopped=stage == 'B' and bad >= 40, validation=proof, protected_state_SHA256=protected(m), checkpoint_sha256=digest(d / 'best.ckpt')))
    for p, h in record['source_sha256'].items():
        assert digest(p) == h
    record.update(status='complete', final_checkpoint=str(out / 'B/best.ckpt'), RNA_stage_B_bitwise_unchanged=True)
    write(out / 'training_manifest.json', record)
    write(out / 'status.json', dict(status='complete', RNA_unchanged=True))

def native8(a):
    from spenhance_rna_atac_export import main as export_main
    args = ['--config', a.config, '--output-dir', a.output_dir, '--device', a.device]
    if a.evaluate16:
        args.append('--evaluate16')
    return export_main(args)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    from spenhance_rna_atac_data import add_preparation_parsers
    add_preparation_parsers(sub)
    q = sub.add_parser('train', help='Train RNA, then fit rank-32 ATAC adapters with RNA parameters frozen; optionally reuse a stage-A checkpoint')
    for n in ['prepared', 'features', 'output-dir']:
        q.add_argument('--' + n, required=True)
    q.add_argument('--rna-epochs', type=int, default=250)
    q.add_argument('--atac-epochs', type=int, default=300)
    q.add_argument('--batch-size', type=int, default=128)
    q.add_argument('--seed', type=int, default=11)
    q.add_argument('--states', type=int, default=1)
    q.add_argument('--stage-a-checkpoint')
    q.add_argument('--stage-a-sha256')
    q.add_argument('--smoke', action='store_true', help='Run a diagnostic on the first 32 spots')
    q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    q.set_defaults(func=train)
    q = sub.add_parser('native8', help='Export native 8-micrometer expression maps from a checkpoint and prepared inference configuration')
    for n in ['config', 'output-dir']:
        q.add_argument('--' + n, required=True)
    q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    q.add_argument('--evaluate16', action='store_true')
    q.set_defaults(func=native8)
    from spenhance_rna_atac_inference import add_parsers
    add_parsers(sub)
    a = p.parse_args(argv)
    a.func(a)
