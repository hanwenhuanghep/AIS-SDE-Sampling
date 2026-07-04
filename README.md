# AIS-SDE-Sampling

Annealed Importance Sampling (AIS) combined with SDE-based diffusion samplers for drawing from multimodal target distributions.

## Contents

- [`anneal_diffusion.ipynb`](anneal_diffusion.ipynb) — Annealed diffusion sampler for a 2D Gaussian mixture target. The notebook:
  1. Builds a Gaussian mixture model (GMM) target density (4 or 20 modes).
  2. Generates reference samples via a tempered Metropolis-Hastings (MH) annealing schedule across a sequence of temperatures, accumulating importance log-weights along the way.
  3. Uses the weighted samples to drive a reverse-time SDE (diffusion) sampler that transports samples from a standard Gaussian to the target distribution.
  4. Compares empirical moments (mean, variance) of the SDE-generated samples against the true GMM moments and visualizes the resulting sample scatter plots.

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

Launch Jupyter and run the notebook top to bottom:

```bash
jupyter notebook anneal_diffusion.ipynb
```

## License

See [LICENSE](LICENSE).
