# AIS-SDE-Sampling

Annealed Importance Sampling (AIS) combined with SDE-based diffusion samplers for drawing from multimodal target distributions.

[`notebooks/anneal_diffusion.ipynb`](notebooks/anneal_diffusion.ipynb) runs an annealed diffusion sampler for a 2D Gaussian mixture target:

1. Builds a Gaussian mixture model (GMM) target density (4 or 20 modes).
2. Generates reference samples via a tempered Metropolis-Hastings (MH) annealing schedule across a sequence of temperatures, accumulating importance log-weights along the way.
3. Uses the weighted samples to drive a reverse-time SDE (diffusion) sampler that transports samples from a standard Gaussian to the target distribution.
4. Compares empirical moments (mean, variance) of the SDE-generated samples against the true GMM moments and visualizes the resulting sample scatter plots.

The reusable pieces of that pipeline live in the `src/` package so they can be imported from other notebooks/scripts instead of being redefined inline:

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

## License

See [LICENSE](LICENSE).
