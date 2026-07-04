"""Gaussian mixture model (GMM) target density and sampling."""

import torch
import torch.distributions as dist


def gmm_log_density_v0(x, weights, means, covs, cut_off):
    num_components = weights.shape[0]
    log_probs = torch.zeros(x.shape[0])
    for i in range(num_components):
        mvn = torch.distributions.MultivariateNormal(means[i], covariance_matrix=covs[i])
        log_probs += weights[i] * torch.exp(mvn.log_prob(x))
    log_probs = torch.log(log_probs + 1e-70)
    log_probs = torch.where(log_probs < cut_off, log_probs, cut_off)
    return log_probs


def gmm_log_density(x, weights, means, covs, cut_off):
    """Numerically stable (log-sum-exp) log-density of a Gaussian mixture, clipped at cut_off."""
    num_components = weights.shape[0]
    log_vals = torch.zeros(x.shape[0], num_components)
    for i in range(num_components):
        mvn = torch.distributions.MultivariateNormal(means[i], covariance_matrix=covs[i])
        log_vals[:, i] = mvn.log_prob(x)
    max_values, _ = torch.max(log_vals, dim=1)
    log_probs = torch.zeros(x.shape[0])
    for i in range(num_components):
        val = torch.exp(log_vals[:, i] - max_values)
        log_probs += weights[i] * val
    log_probs = max_values + torch.log(log_probs)
    log_probs = torch.where(log_probs < cut_off, log_probs, cut_off)
    return log_probs


def generate_multivariate_gmm(num_samples, weights, means, covs):
    """Draw i.i.d. samples directly from the GMM (used as ground truth for comparison)."""
    mix = dist.Categorical(probs=weights)
    comp = dist.MultivariateNormal(loc=means, covariance_matrix=covs)
    gmm = dist.MixtureSameFamily(mix, comp)
    return gmm.sample(torch.Size([num_samples]))
