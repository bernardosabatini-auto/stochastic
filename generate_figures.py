"""Generate performance figures for the stochastic synapse network report."""

import torch
import matplotlib.pyplot as plt
import numpy as np
from stochastic_network import StochasticBernoulliNetwork

N = 200_000  # samples per p value


def panel_a(ax):
    """Empirical vs theoretical output probability."""
    net = StochasticBernoulliNetwork(K=16)
    p_values = torch.linspace(0.0, 1.0, 101)
    empirical = []
    for p_val in p_values:
        with torch.no_grad():
            out = net(p_val.expand(N))
        empirical.append(out.mean().item())

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal: P(out=1) = p")
    ax.plot(p_values.numpy(), empirical, "o", ms=3, color="C0", label=f"Empirical (K=16, N={N:,})")
    ax.set_xlabel("Input p")
    ax.set_ylabel("P(output = 1)")
    ax.set_title("A. Output probability vs input")
    ax.legend(fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")


def panel_b(ax):
    """Absolute error vs p for several K values."""
    K_values = [4, 8, 12, 16]
    p_values = torch.linspace(0.0, 1.0, 101)

    for K in K_values:
        net = StochasticBernoulliNetwork(K=K)
        errors = []
        for p_val in p_values:
            with torch.no_grad():
                out = net(p_val.expand(N))
            errors.append(abs(out.mean().item() - p_val.item()))
        ax.plot(p_values.numpy(), errors, lw=1.2, label=f"K={K}")

    ax.set_xlabel("Input p")
    ax.set_ylabel("|P(output=1) - p|")
    ax.set_title("B. Absolute error vs input")
    ax.legend(fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.2)


def panel_c(ax):
    """Max absolute error vs K (precision scaling)."""
    K_range = range(2, 25)
    p_test = torch.linspace(0.01, 0.99, 51)
    max_errors = []

    for K in K_range:
        net = StochasticBernoulliNetwork(K=K)
        worst = 0.0
        for p_val in p_test:
            with torch.no_grad():
                out = net(p_val.expand(N))
            err = abs(out.mean().item() - p_val.item())
            worst = max(worst, err)
        max_errors.append(worst)

    ax.semilogy(list(K_range), max_errors, "o-", ms=4, color="C0", label="Empirical max error")
    ax.semilogy(list(K_range), [2 ** (-k) for k in K_range], "k--", lw=1, label=r"Theoretical bound $2^{-K}$")
    ax.set_xlabel("K (number of random bits)")
    ax.set_ylabel("Max |P(output=1) - p|")
    ax.set_title("C. Precision scaling with K")
    ax.legend(fontsize=8)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle("Stochastic Synapse Network Performance", fontsize=13, fontweight="bold")

    panel_a(axes[0])
    panel_b(axes[1])
    panel_c(axes[2])

    plt.tight_layout()
    fig.savefig("figures/performance.png", dpi=200, bbox_inches="tight")
    print("Saved figures/performance.png")


if __name__ == "__main__":
    main()
