"""Demonstration and validation of the Stochastic Categorical Network."""

import torch
import torch.nn.functional as F
from stochastic_categorical import StochasticCategoricalNetwork


def test_case(net, logits_1d, label, N=200_000):
    """Run N samples and compare empirical frequencies to softmax probabilities."""
    k = logits_1d.shape[0]
    logits = logits_1d.unsqueeze(0).expand(N, -1)

    with torch.no_grad():
        one_hot = net(logits)

    empirical = one_hot.mean(dim=0)
    expected = F.softmax(logits_1d, dim=0)

    print(f"\n  {label}")
    print(f"  Logits: {logits_1d.tolist()}")
    print(f"  {'Cat':>4s}  {'Expected':>10s}  {'Empirical':>10s}  {'Error':>10s}")
    print(f"  {'-' * 40}")
    for i in range(k):
        err = empirical[i].item() - expected[i].item()
        print(f"  {i:4d}  {expected[i].item():10.4f}  {empirical[i].item():10.4f}  {err:+10.4f}")


def main():
    N = 200_000

    print("=" * 60)
    print("Stochastic Synapse Network: Categorical Sampler")
    print("=" * 60)

    # --- k=3 categories ---
    print(f"\n--- k = 3 categories, K = 16 bits, N = {N:,} ---")
    net3 = StochasticCategoricalNetwork(k=3, K=16)

    test_case(net3, torch.tensor([0.0, 0.0, 0.0]), "Uniform (equal logits)")
    test_case(net3, torch.tensor([1.0, 0.0, 0.0]), "Skewed toward cat 0")
    test_case(net3, torch.tensor([2.0, 1.0, 0.0]), "Graduated logits")
    test_case(net3, torch.tensor([10.0, 0.0, 0.0]), "Strongly peaked at cat 0")

    # --- k=5 categories ---
    print(f"\n--- k = 5 categories, K = 16 bits, N = {N:,} ---")
    net5 = StochasticCategoricalNetwork(k=5, K=16)

    test_case(net5, torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0]),
              "Bell-shaped logits")
    test_case(net5, torch.tensor([0.0, 0.0, 0.0, 0.0, 5.0]),
              "Peaked at cat 4")

    # --- k=10 categories ---
    print(f"\n--- k = 10 categories, K = 16 bits, N = {N:,} ---")
    net10 = StochasticCategoricalNetwork(k=10, K=16)

    test_case(net10, torch.zeros(10), "Uniform over 10 categories")
    test_case(net10, torch.arange(10).float(), "Linearly increasing logits")


if __name__ == "__main__":
    main()
