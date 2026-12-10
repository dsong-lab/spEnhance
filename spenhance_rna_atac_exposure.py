import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from spenhance_rna_atac_data import build, digest, write, inputs, output_dir, execution_stamp
from spenhance_rna_atac_geometry import geometry

def original_objective(mu, y, model, exposure):
    from scipy.special import gammaln
    if model.atac_loss != 'poisson_bce':
        raise ValueError('Unsupported RNA-ATAC objective')
    bce = np.where(y > 0, -np.log(-np.expm1(-mu)), mu)
    return (mu - y * np.log(mu) + gammaln(y + 1) + model.detection_weight * bce).sum()

def solve_qp(L, hard, A16, An, bn, strength, solver_path=None):
    if solver_path and str(Path(solver_path).resolve()) not in sys.path:
        sys.path.insert(0, str(Path(solver_path).resolve()))
    t = time.time()
    n = len(hard)
    Aeq = sparse.vstack([A16, An], format='csc')
    b = np.r_[np.ones(A16.shape[0]), bn]
    if strength == 0:
        u = hard.copy()
        info = dict(status='identity', iter=0)
    else:
        try:
            import osqp
        except ImportError as exc:
            raise RuntimeError('Recovery requires osqp. Install requirements-atac.txt or specify its installation directory with --solver-path.') from exc
        H = sparse.eye(n, format='csc') + strength * L
        A = sparse.vstack([Aeq, sparse.eye(n, format='csc')], format='csc')
        solver = osqp.OSQP()
        solver.setup(P=sparse.triu(H, format='csc'), q=-hard, A=A, l=np.r_[b, np.full(n, 1e-05)], u=np.r_[b, np.full(n, np.inf)], verbose=False, eps_abs=1e-09, eps_rel=1e-09, max_iter=40000, polishing=True, adaptive_rho=True, check_termination=25)
        solver.warm_start(x=hard)
        res = solver.solve()
        if res.info.status_val not in [1, 2]:
            raise RuntimeError('QP failed: ' + res.info.status)
        u = np.asarray(res.x)
        info = {k: getattr(res.info, k) for k in ['status', 'iter', 'prim_res', 'dual_res']}
        info['osqp_version'] = osqp.__version__
    if not np.isfinite(u).all() or u.min() <= 0:
        raise ValueError('Invalid recovered exposure')
    e16 = float(abs(A16 @ u - 1).max())
    en = float(abs(An @ u - bn).max())
    if max(e16, en) > 1e-07:
        raise ValueError('Mass conservation failed')
    info.update(lambda_value=strength, mass16_max_relative_residual=e16, native64_max_relative_residual=en, min_exposure=float(u.min()), max_exposure=float(u.max()), floor_bins=int((u <= 1.0001e-05).sum()), roughness=float(u @ (L @ u)), seconds=time.time() - t)
    return (u, info)

def recover(a):
    import torch
    from torch.utils.data import DataLoader
    from spenhance_rna_atac import load_model
    out = output_dir(a.output_dir)
    tr, va, _, scale, meta, arrays = build(a.prepared, a.features)
    del tr
    gc.collect()
    model = load_model(a.checkpoint, 'cpu').eval()
    model.requires_grad_(False)
    if model.graph_model != 'gcn':
        raise ValueError('Released recovery protocol is verified for GCN only')
    np.testing.assert_array_equal(model.atac_minimum.numpy(), scale.minimum)
    np.testing.assert_array_equal(model.atac_scale.numpy(), scale.scale)
    g, _, protocol = geometry(a.geometry, len(meta['spot_ids']), scale.train_exposure)
    rc = g['rc']
    parent = g['parent']
    shape = tuple(g['shape'])
    ns = len(meta['spot_ids'])
    nf = len(meta['atac_names'])
    N = len(parent)
    base = np.load(a.hard_maps, mmap_mode='r')
    if base.shape != (nf, N):
        raise ValueError('ATAC hard map must have axis(feature,native_bin) in prepared order')
    source_paths = [a.checkpoint, a.hard_maps, Path(a.prepared) / 'prepared.json', Path(a.prepared) / 'atac_scaling.npz']
    if a.rna_map:
        source_paths.append(a.rna_map)
    validation_path = Path(a.validation_prediction) if a.validation_prediction else None
    if validation_path:
        source_paths.append(validation_path)
    source = inputs(source_paths)
    lambdas = sorted(set(a.lambdas))
    if 0.0 not in lambdas or any((not np.isfinite(x) or x < 0 for x in lambdas)):
        raise ValueError('Finite nonnegative candidates including0 required')
    hard = scale.train_exposure[parent].astype(float)
    index = np.full(shape, -1, int)
    index[rc[:, 0], rc[:, 1]] = np.arange(N)
    edges = []
    for x, y in [(index[:-1], index[1:]), (index[:, :-1], index[:, 1:])]:
        ok = (x >= 0) & (y >= 0)
        edges.append((x[ok], y[ok]))
    ea = np.concatenate([e[0] for e in edges])
    eb = np.concatenate([e[1] for e in edges])
    adj = sparse.coo_matrix((np.ones(2 * len(ea)), (np.r_[ea, eb], np.r_[eb, ea])), shape=(N, N)).tocsr()
    L = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
    mask = np.asarray(va.rna.mask, bool).ravel()
    side = va.rna.mask.shape[0]
    K = int(mask.sum())
    off = np.stack(np.meshgrid(np.arange(side) - side // 2, np.arange(side) - side // 2, indexing='ij'), -1).reshape(-1, 2)[mask]
    xy = (va.rna.locs[:, None, :] + off[None, :, :])[..., ::-1] * 16.0
    aff = np.array(protocol['geometry']['affine_rc_to_xy'])
    at = ((xy - aff[0]) @ np.linalg.inv(aff[1:])).reshape(-1, 2)
    lo = np.floor(at).astype(int)
    frac = at - lo
    rows = []
    cols = []
    vals = []
    for dr, dc in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        r = lo[:, 0] + dr
        c = lo[:, 1] + dc
        w = (frac[:, 0] if dr else 1 - frac[:, 0]) * (frac[:, 1] if dc else 1 - frac[:, 1])
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1]) & (w > 1e-14)
        ids = np.flatnonzero(ok)
        target = index[r[ids], c[ids]]
        keep = target >= 0
        rows.append(ids[keep])
        cols.append(target[keep])
        vals.append(w[ids[keep]])
    J = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ns * K, N)).tocsr()
    outside = 1 - np.asarray(J.sum(1)).ravel()
    if outside.min() < -1e-12:
        raise ValueError('Invalid native-node interpolation')
    np.testing.assert_allclose(J @ np.ones(N) + outside, 1, atol=1e-14)
    rates = np.lib.format.open_memmap(out / 'native_rates.npy', mode='w+', dtype='float32', shape=(ns, K, nf))
    cache = np.load(validation_path, mmap_mode='r') if validation_path else np.lib.format.open_memmap(out / 'native_original_mu.npy', mode='w+', dtype='float32', shape=(ns, nf))
    if cache.shape != (ns, nf):
        raise ValueError('Validation cache shape mismatch')
    nodeweights = np.empty((ns, K))
    rna_sq = 0.0
    maxdiff = 0.0
    with torch.inference_mode():
        for start in range(0, ns, 64):
            stop = min(start + 64, ns)
            x = torch.as_tensor(np.asarray(va.rna.x[start:stop]), dtype=torch.float32)
            r, z = model(x)
            pr = r[:, mask].mean(1)
            pa = z[:, mask].mean(1)
            mu = model.expected_counts(pa, torch.tensor(scale.exposure('val')[start:stop])).numpy()
            if validation_path:
                np.testing.assert_allclose(mu, cache[start:stop], rtol=0.0003, atol=3e-05)
                maxdiff = max(maxdiff, float(abs(mu - cache[start:stop]).max()))
            else:
                cache[start:stop] = mu
            rna_sq += float(((pr.numpy() - np.asarray(va.rna.y[start:stop])) ** 2).sum())
            rate = (model.atac_minimum + model.atac_scale * z[:, mask].clamp_min(0) + model.eps).numpy()
            rates[start:stop] = rate
            rd = rate.astype(float)
            cm = np.asarray(cache[start:stop], dtype=float)
            nodeweights[start:stop] = np.einsum('snj,sj->sn', rd, cm / rd.sum(1)) / cm.sum(1)[:, None]
            if start % 2048 == 0:
                print('RECOVER NATIVE', stop, ns, flush=True)
    rates.flush()
    np.testing.assert_allclose(nodeweights.sum(1), 1, atol=1e-13)
    group = sparse.coo_matrix((nodeweights.ravel(), (np.repeat(np.arange(ns), K), np.arange(ns * K))), shape=(ns, ns * K)).tocsr()
    native = (group @ J).tocsr()
    bn = np.asarray(native.sum(1)).ravel()
    An = native @ sparse.diags(1 / hard)
    total16 = np.zeros(N)
    for j in range(0, nf, 32):
        block = np.asarray(base[j:j + 32], dtype=float)
        if not np.isfinite(block).all() or block.min() < 0:
            raise ValueError('Invalid hard map')
        total16 += block.sum(0)
    parent_total = np.bincount(parent, weights=total16, minlength=ns)
    if (parent_total <= 0).any():
        raise ValueError('Zero spot total cannot define relative conservation')
    A16 = sparse.coo_matrix((total16 / parent_total[parent] / hard, (parent, np.arange(N))), shape=(ns, N)).tocsr()
    fields = {}
    solver_rows = []
    for strength in lambdas:
        print('SOLVE', strength, flush=True)
        u, info = solve_qp(L, hard, A16, An, bn, strength, a.solver_path)
        fields[strength] = u
        solver_rows.append(info)
        np.save(out / ('exposure_lambda' + str(float(strength)).replace('.', 'p') + '.npy'), u)
    pd.DataFrame(solver_rows).to_csv(out / 'solver_conservation.csv', index=False)
    curves = []
    for strength in lambdas:
        nodefield = (J @ (fields[strength] / hard) + outside).reshape(ns, K)
        obj = 0.0
        sq = 0.0
        mass = 0.0
        for start in range(0, ns, 64):
            stop = min(start + 64, ns)
            rate = np.asarray(rates[start:stop], dtype=float)
            cm = np.asarray(cache[start:stop], dtype=float)
            mu = cm if strength == 0 else cm * np.einsum('snj,sn->sj', rate, nodefield[start:stop]) / rate.sum(1)
            y = np.asarray(arrays['atac_val'][start:stop], dtype=float)
            obj += original_objective(mu, y, model, scale.exposure('val')[start:stop])
            sq += ((mu - y) ** 2).sum()
            mass = max(mass, float(abs(mu.sum(1) / cm.sum(1) - 1).max()))
        if mass > 1e-07:
            raise ValueError('Native64 prediction mass mismatch')
        curves.append(dict(lambda_value=strength, original_ATAC_objective=float(obj / (ns * nf)), validation_counts_RMSE=float(np.sqrt(sq / (ns * nf))), max_native_spot_total_relative_error=mass))
    best = min((r['original_ATAC_objective'] for r in curves))
    selected = next((r['lambda_value'] for r in curves if r['original_ATAC_objective'] <= best + 1e-08))
    pd.DataFrame(curves).to_csv(out / 'native64_validation_lambda_sweep.csv', index=False)
    write(out / 'selected_lambda.json', dict(selected_lambda=selected, selection_uses16um_reference=False, criterion=model.atac_loss, lambda_candidates=lambdas, tie_tolerance=1e-08))
    corrected = np.lib.format.open_memmap(out / 'atac_conservative_T.npy', mode='w+', dtype='float64', shape=base.shape)
    totals = np.zeros(ns)
    ratio = fields[selected] / hard
    for j in range(0, nf, 32):
        b = np.asarray(base[j:j + 32], dtype=float) * ratio
        corrected[j:j + 32] = b
        totals += np.bincount(parent, weights=b.sum(0), minlength=ns)
    corrected.flush()
    err = float(abs(totals / parent_total - 1).max())
    if err > 1e-07:
        raise ValueError('Final map mass mismatch')
    after = inputs([x['path'] for x in source])
    if after != source:
        raise ValueError('Frozen checkpoint/maps/source modified')
    write(out / 'recovery_manifest.json', dict(status='complete', selected_lambda=selected, atac_loss=model.atac_loss, no_training=True, RNA_unchanged=True, RNA_validation_MSE=rna_sq / arrays['rna_val'].size, source_inputs=source, prepared=str(Path(a.prepared).resolve()), features=str(Path(a.features).resolve()), geometry=str(Path(a.geometry).resolve()), geometry_inputs=inputs([Path(a.geometry) / n for n in ['geometry.npz', 'weights.npz', 'protocol.json']]), ATAC_original_cache_max_abs_diff=maxdiff, final_max_spot_total_relative_error=err, total_ratio=float(totals.sum() / parent_total.sum()), selected_exposure_floor_bins=int((fields[selected] <= 1.0001e-05).sum()), selected_exposure_floor_fraction=float((fields[selected] <= 1.0001e-05).mean()), selected_correction_quantiles=np.quantile(ratio, [0, 0.001, 0.01, 0.5, 0.99, 0.999, 1]), constraints='combined selected ATAC features per source spot; native64 disk and native16 parentSUM; not each peak', native_rule='original node-to-peak responsibilities transport frozen means; same positive field bilinearly sampled, neutral1 outside', sources_unchanged=True, reference_used_for_selection=False, outputs=inputs([out / 'atac_conservative_T.npy', out / 'selected_lambda.json']), execution=execution_stamp()))
