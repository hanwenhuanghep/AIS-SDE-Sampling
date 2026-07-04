"""Tempered Metropolis-Hastings sampler used to build annealed reference samples."""

import torch

from src.target import gmm_log_density


def generate_mh(num_samples, num_burns, x0, weights, means, covs, cut_off, ti):
    """Run a single-chain MH sampler at temperature ti, discarding the first num_burns draws."""
    samples = []
    for i in range(num_samples + num_burns):
        x1 = x0 + torch.sqrt(ti) * torch.randn(means.shape[1])
        rate = gmm_log_density(x1, weights, means, covs, cut_off) - gmm_log_density(x0, weights, means, covs, cut_off)
        x1 = torch.where(torch.rand(1) < torch.exp(rate / ti), x1, x0)
        x0 = x1
        if i >= num_burns:
            samples.append(x1)
            if i % 5000 == 0:
                print(i)
    return torch.cat(samples).view(-1, means.shape[1])


def generate_mh_multiple(x0, num_burns, weights, means, covs, cut_off, ti):
    """Vectorized MH update applied in parallel to a batch of chains (one per row of x0)."""
    for _ in range(num_burns):
        x1 = x0 + torch.sqrt(ti) * torch.randn(x0.shape)
        rate = gmm_log_density(x1, weights, means, covs, cut_off) - gmm_log_density(x0, weights, means, covs, cut_off)
        rate = rate[:, None].repeat(1, x1.shape[1])
        u = torch.rand(x0.shape[0])[:, None].repeat(1, x1.shape[1])
        x1 = torch.where(u < torch.exp(rate / ti), x1, x0)
        x0 = x1
    return x1
