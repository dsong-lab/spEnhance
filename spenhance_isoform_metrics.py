import numpy as np, torch

def gene_sum(x, parents, n):
    out = np.zeros((len(x), n), dtype=np.float64)
    for j, g in enumerate(parents):
        out[:, g] += x[:, j]
    return out

def measure(iso, y, parents, scale, n_genes, fallback=None):
    p = np.asarray(iso, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    gp = gene_sum(p, parents, n_genes)
    gy = gene_sum(y, parents, n_genes)
    ps = gp[:, parents]
    ys = gy[:, parents]
    sizes = np.bincount(parents, minlength=n_genes)
    backup = np.asarray(fallback, dtype=np.float64).copy() if fallback is not None else np.broadcast_to(1 / sizes[parents], p.shape).copy()
    pp = np.divide(p, ps, out=backup, where=ps > 0)
    tt = np.divide(y, ys, out=np.zeros_like(y), where=ys > 0)
    mid = (pp + tt) * 0.5
    from scipy.special import xlogy
    js = 0.5 * (xlogy(pp, np.divide(pp, mid, out=np.ones_like(pp), where=mid > 0)) + xlogy(tt, np.divide(tt, mid, out=np.ones_like(tt), where=mid > 0)))
    jg = gene_sum(js, parents, n_genes)
    sizes = np.bincount(parents, minlength=n_genes)
    valid = (gy > 0) & (sizes > 1)
    den = valid.sum(0)
    eligible = den > 0
    genejs = np.divide((jg * valid).sum(0), den, out=np.zeros(n_genes), where=den > 0)
    ratio = float(gp.sum() / gy.sum())
    return dict(js=float(genejs[eligible].mean()) if eligible.any() else 0.0, js_genes=int(eligible.sum()), mse=float(np.mean(((p - y) / scale) ** 2)), gene=float(np.mean(gp.clip(1e-08) - gy * np.log(gp.clip(1e-08)))), gene_mse=float(np.mean((gp - gy) ** 2)), gene_rmse=float(np.sqrt(np.mean((gp - gy) ** 2))), pred_total=float(gp.sum()), target_total=float(gy.sum()), total_ratio=ratio, abundance_bias=float(abs(np.log(ratio))), gene_positive_rmse=float(np.sqrt(np.mean((gp[gy > 0] - gy[gy > 0]) ** 2))))
