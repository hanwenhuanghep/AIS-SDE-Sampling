"""Shared plotting helpers."""

import matplotlib.pyplot as plt


def plot_trajectories_sb(traj, x1, legend=True):
    n = 1000
    plt.figure(figsize=(10, 10))
    plt.scatter(traj[-1, :n, 0], traj[-1, :n, 1], s=20, alpha=1, c="blue")
    plt.scatter(x1[:, 0], x1[:, 1], s=20, alpha=1, c="green")
    if legend:
        plt.legend([r"$p_0$", r"$p_t$", r"$p_1$", r"$X_t \mid X_0$"])
    plt.xticks([])
    plt.yticks([])
    plt.axis("off")
