# AIS-SDE-Sampling

Annealed Importance Sampling (AIS) combined with SDE-based diffusion samplers for drawing from multimodal target distributions.

Code for

> Hanwen Huang and Qinglong Yang. "Sampling via generalized Schrödinger–Föllmer process."
> *Statistics and Computing*, 36, 259, 2026.

## Overview

Drawing samples from an unnormalized density, for example a Bayesian posterior, is hard when the
target has many well-separated modes; standard MCMC tends to get stuck in one of them. This
repository implements a diffusion-based alternative. A stochastic differential equation (SDE) on
the unit time interval transports a simple reference distribution (a standard Gaussian) to the
target. The drift of this SDE, a generalized Schrödinger–Föllmer process, is estimated by Monte
Carlo with importance weights. To make that estimate reliable for multimodal targets, the weighted
samples are produced by annealed importance sampling: tempered Metropolis–Hastings moves are run
across a sequence of temperatures while importance log-weights are accumulated. Both a plain
(Brownian-bridge) drift and a variance-preserving (VP) SDE drift are provided.

## Example

[`notebooks/anneal_diffusion.ipynb`](notebooks/anneal_diffusion.ipynb) runs an annealed diffusion sampler for a 2D Gaussian mixture target:

1. Builds a Gaussian mixture model (GMM) target density (4 or 20 modes).
2. Generates reference samples via a tempered Metropolis-Hastings (MH) annealing schedule across a sequence of temperatures, accumulating importance log-weights along the way.
3. Uses the weighted samples to drive a reverse-time SDE (diffusion) sampler that transports samples from a standard Gaussian to the target distribution.
4. Compares empirical moments (mean, variance) of the SDE-generated samples against the true GMM moments and visualizes the resulting sample scatter plots.

The reusable pieces of that pipeline live in the `src/` package so they can be imported from other notebooks/scripts instead of being redefined inline.

## Repository structure

```
AIS-SDE-Sampling/
├── notebooks/
│   └── anneal_diffusion.ipynb   # end-to-end experiment: imports src/, runs the pipeline, plots results
├── src/
│   ├── target.py                # GMM log-density and exact GMM sampling
│   ├── mh_sampler.py             # tempered/annealed Metropolis-Hastings samplers
│   ├── sde_sampler.py            # VP-SDE noise schedule and importance-weighted drift terms
│   └── plotting.py               # shared plotting helpers
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

Launch Jupyter from the repository root and run the notebook top to bottom:

```bash
jupyter notebook notebooks/anneal_diffusion.ipynb
```

The notebook adds the repo root to `sys.path` so `from src... import ...` resolves correctly regardless of where Jupyter is launched from within the repo.

## Citation

If you use this code, please cite:

```bibtex
@article{huang2026sampling,
  title   = {Sampling via generalized {S}chr{\"o}dinger--{F}{\"o}llmer process},
  author  = {Huang, Hanwen and Yang, Qinglong},
  journal = {Statistics and Computing},
  volume  = {36},
  pages   = {259},
  year    = {2026}
}
```

## License

See [LICENSE](LICENSE).
