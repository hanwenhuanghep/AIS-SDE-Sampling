"""Noise schedule and drift term for the reverse-time SDE diffusion sampler.

The schedule is either linear (`sort=1`, beta_min -> beta_max) or exponential-decay
(`sort=0`, controlled by `time_inverse`).
"""

import torch


def beta_fun(t, beta_min=1.0, beta_max=100.0, sort=1, time_inverse=10.0):
    t = torch.tensor(t)
    if sort == 1:
        return beta_max + (beta_min - beta_max) * t
    return time_inverse * torch.exp(-time_inverse * t)


def beta_ifun(t, beta_min=1.0, beta_max=100.0, sort=1, time_inverse=10.0):
    """exp(-1/2 * integral of beta from t to 1)"""
    t = torch.tensor(t)
    if sort == 1:
        var = 0.5 * (beta_max + beta_min) - beta_max * t - 0.5 * (beta_min - beta_max) * t**2
    else:
        var = torch.exp(-time_inverse * t) - torch.exp(-torch.tensor(time_inverse))
    return torch.exp(-0.5 * var)


def var_fun(t, beta_min=1.0, beta_max=100.0, sort=1, time_inverse=10.0):
    """1 - exp(-integral of beta from t to 1)"""
    t = torch.tensor(t)
    if sort == 1:
        var = 0.5 * (beta_max + beta_min) - beta_max * t - 0.5 * (beta_min - beta_max) * t**2
    else:
        var = torch.exp(-time_inverse * t) - torch.exp(-torch.tensor(time_inverse))
    return torch.tensor(1) - torch.exp(-var)


def ut_fun(x, t, x0, x1, log_weights):
    """Importance-weighted drift estimate under the plain (non-annealed) bridge."""
    x = x[None, :].repeat(x1.shape[0], 1)
    x0 = x0[None, :].repeat(x1.shape[0], 1)
    f0 = torch.sum((x1 - x0) ** 2 / 2 - (x1 - x) ** 2 / 2 / (1 - t), 1)
    f0 = f0 - torch.max(f0)
    f0 = f0 + log_weights
    f0 = torch.where(f0 > -50, f0, -50)
    ft = torch.exp(f0)
    return torch.mean(torch.einsum("ij,i->ij", x1 - x, ft), 0) / torch.mean(ft, 0) / (1 - t)


def utt_fun(x, t, x0, x1, log_weights, beta_min=1.0, beta_max=100.0, sort=1, time_inverse=10.0):
    """Importance-weighted drift estimate under the variance-preserving (VP) SDE bridge."""
    if sort == 1:
        tmp = 0.5 * torch.tensor(beta_max + beta_min)
    else:
        tmp = torch.tensor(1) - torch.exp(-torch.tensor(time_inverse))
    var_up = torch.exp(-0.5 * tmp)
    var_down = 1 - torch.exp(-tmp)

    x = x[None, :].repeat(x1.shape[0], 1)
    x0 = x0[None, :].repeat(x1.shape[0], 1)

    bi_t = beta_ifun(t, beta_min, beta_max, sort, time_inverse)
    vf_t = var_fun(t, beta_min, beta_max, sort, time_inverse)

    f0 = torch.sum((x1 - x0 * var_up) ** 2 / 2 / var_down - (x1 - x * bi_t) ** 2 / 2 / vf_t, 1)
    f0 = f0 - torch.max(f0)
    f0 = f0 + log_weights
    f0 = torch.where(f0 > -70, f0, -70)
    ft = torch.exp(f0)

    b_t = beta_fun(t, beta_min, beta_max, sort, time_inverse)
    return b_t * bi_t * torch.mean(torch.einsum("ij,i->ij", x1 - x * bi_t, ft), 0) / torch.mean(ft, 0) / vf_t
