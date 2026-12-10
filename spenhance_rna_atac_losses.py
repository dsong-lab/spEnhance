import torch

def constant_lgamma(x):
    if x.requires_grad:
        raise ValueError('constant_lgamma cannot detach a trainable parameter')
    return torch.lgamma(x.cpu()).to(x.device) if x.is_cuda else torch.lgamma(x)

def observation(z, exposure, minimum, scale, eps=1e-08):
    rate = minimum + scale * z.clamp_min(0) + eps
    return rate * exposure.reshape(-1, 1)

def detection_nll(mu, y):
    positive = -torch.log(-torch.expm1(-mu))
    return torch.where(y > 0, positive, mu)

def atac_objective(z, y, exposure, minimum, scale, kind='poisson_bce', theta=1.0, detection_weight=0.1, huber_beta=1.0, eps=1e-08):
    if kind != 'poisson_bce':
        raise ValueError('spEnhanceRnaAtac uses poisson_bce')
    if not (theta > 0 and huber_beta > 0 and (detection_weight >= 0) and (eps > 0)):
        raise ValueError('Invalid likelihood hyperparameters')
    mu = observation(z, exposure, minimum, scale, eps)
    poisson = mu - y * mu.log() + constant_lgamma(y + 1)
    return poisson.mean() + detection_weight * detection_nll(mu, y).mean()
