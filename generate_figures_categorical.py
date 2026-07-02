"""Generate performance figures for the categorical stochastic network report."""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from stochastic_categorical import StochasticCategoricalNetwork

N = 200_000


def panel_a(ax):
    """Empirical vs expected probabilities for k=5 with bell-shaped logits."""
    k = 5
    net = StochasticCategoricalNetwork(k=k, K=16)
    logits = torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0])
    expected = F.softmax(logits, dim=0).numpy()

    logits_batch = logits.unsqueeze(0).expand(N, -1)
    with torch.no_grad():
        one_hot = net(logits_batch)
    empirical = one_hot.mean(dim=0).numpy()

    x = np.arange(k)
    width = 0.35
    ax.bar(x - width / 2, expected, width, label="Expected (softmax)", color="C0", alpha=0.8)
    ax.bar(x + width / 2, empirical, width, label=f"Empirical (N={N:,})", color="C1", alpha=0.8)
    ax.set_xlabel("Category")
    ax.set_ylabel("Probability")
    ax.set_title("A. k=5, bell-shaped logits [1,2,3,2,1]")
    ax.set_xticks(x)
    ax.legend(fontsize=8)


def panel_b(ax):
    """Empirical vs expected for k=10 with linearly increasing logits."""
    k = 10
    net = StochasticCategoricalNetwork(k=k, K=16)
    logits = torch.arange(k).float()
    expected = F.softmax(logits, dim=0).numpy()

    logits_batch = logits.unsqueeze(0).expand(N, -1)
    with torch.no_grad():
        one_hot = net(logits_batch)
    empirical = one_hot.mean(dim=0).numpy()

    x = np.arange(k)
    width = 0.35
    ax.bar(x - width / 2, expected, width, label="Expected (softmax)", color="C0", alpha=0.8)
    ax.bar(x + width / 2, empirical, width, label=f"Empirical (N={N:,})", color="C1", alpha=0.8)
    ax.set_xlabel("Category")
    ax.set_ylabel("Probability")
    ax.set_title("B. k=10, logits [0,1,...,9]")
    ax.set_xticks(x)
    ax.legend(fontsize=8)


def panel_c(ax):
    """Total variation distance vs K for several k values."""
    K_range = range(4, 25)
    p_configs = {
        "k=3": torch.tensor([2.0, 1.0, 0.0]),
        "k=5": torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0]),
        "k=10": torch.arange(10).float(),
    }

    for label, logits in p_configs.items():
        k = logits.shape[0]
        expected = F.softmax(logits, dim=0)
        tvs = []
        for K in K_range:
            net = StochasticCategoricalNetwork(k=k, K=K)
            logits_batch = logits.unsqueeze(0).expand(N, -1)
            with torch.no_grad():
                one_hot = net(logits_batch)
            empirical = one_hot.mean(dim=0)
            tv = 0.5 * (empirical - expected).abs().sum().item()
            tvs.append(tv)
        ax.plot(list(K_range), tvs, "o-", ms=3, label=label)

    ax.set_xlabel("K (bits per category)")
    ax.set_ylabel("Total variation distance")
    ax.set_title("C. Convergence with precision K")
    ax.legend(fontsize=8)
    ax.set_yscale("log")


def panel_d(ax):
    """Empirical vs expected across many logit scales (scatter plot)."""
    net = StochasticCategoricalNetwork(k=5, K=16)
    all_expected = []
    all_empirical = []

    # Test many different logit configurations
    torch.manual_seed(42)
    for _ in range(40):
        logits = torch.randn(5) * 2
        expected = F.softmax(logits, dim=0)
        logits_batch = logits.unsqueeze(0).expand(N, -1)
        with torch.no_grad():
            one_hot = net(logits_batch)
        empirical = one_hot.mean(dim=0)
        all_expected.extend(expected.tolist())
        all_empirical.extend(empirical.tolist())

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
    ax.scatter(all_expected, all_empirical, s=12, alpha=0.6, color="C0",
               label="40 random logit vectors")
    ax.set_xlabel("Expected probability (softmax)")
    ax.set_ylabel("Empirical probability")
    ax.set_title("D. Scatter: 40 random logit configs, k=5")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Stochastic Categorical Network Performance (Gumbel-Max)",
                 fontsize=14, fontweight="bold")

    panel_a(axes[0, 0])
    panel_b(axes[0, 1])
    panel_c(axes[1, 0])
    panel_d(axes[1, 1])

    plt.tight_layout()
    fig.savefig("figures/categorical_performance.png", dpi=200, bbox_inches="tight")
    print("Saved figures/categorical_performance.png")


if __name__ == "__main__":
    main()
