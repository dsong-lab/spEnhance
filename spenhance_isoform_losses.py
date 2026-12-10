import torch

def usage_divergence(predicted, observed, parent_index, n_parents, parent_sizes, kind='js', depth_tau=10.0, return_stats=False):
    if kind != 'js':
        raise ValueError('spEnhanceIsoform usage training only supports JS divergence')
    eps = 1e-08
    predicted = predicted.clamp_min(0)
    observed = observed.clamp_min(0)
    index = parent_index.unsqueeze(0).expand(predicted.shape[0], -1)
    ptotal = predicted.new_zeros((predicted.shape[0], n_parents)).scatter_add(1, index, predicted)
    total = observed.new_zeros((observed.shape[0], n_parents)).scatter_add(1, index, observed)
    q = (predicted + eps) / (ptotal.gather(1, index) + eps * parent_sizes[parent_index])
    p = observed / total.gather(1, index).clamp_min(eps)
    middle = (p + q) * 0.5
    terms = 0.5 * (p * (p.clamp_min(eps).log() - middle.clamp_min(eps).log()) + q * (q.log() - middle.clamp_min(eps).log()))
    div = predicted.new_zeros(ptotal.shape).scatter_add(1, index, terms)
    weights = total / (total + depth_tau).clamp_min(eps) * (parent_sizes > 1)
    numerator = (div * weights).sum()
    denominator = weights.sum()
    return (numerator, denominator) if return_stats else numerator / denominator.clamp_min(eps)
