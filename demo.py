"""Demonstration and validation of the Stochastic Bernoulli Network."""

import torch
from stochastic_network import StochasticBernoulliNetwork


def main():
    N = 100_000  # samples per p value
    p_values = torch.linspace(0.0, 1.0, 11)  # 0.0, 0.1, ..., 1.0

    print("=" * 65)
    print("Stochastic Synapse Network: Bernoulli(p) Sampler")
    print("=" * 65)

    # --- Test with default K=16 ---
    net = StochasticBernoulliNetwork(K=16)
    print(f"\nK = {net.K} bits  |  Precision: 2^-{net.K} = {2**-net.K:.2e}")
    print(f"Samples per p value: {N:,}\n")

    print(f"{'p':>6s}  {'Empirical P(1)':>14s}  {'Error':>10s}")
    print("-" * 36)

    for p_val in p_values:
        p_batch = p_val.expand(N)
        with torch.no_grad():
            outputs = net(p_batch)
        empirical = outputs.mean().item()
        error = empirical - p_val.item()
        print(f"{p_val.item():6.2f}  {empirical:14.4f}  {error:+10.4f}")

    # --- Precision vs K ---
    print("\n" + "=" * 65)
    print("Effect of K (number of random bits) on precision")
    print("=" * 65)
    print(f"\nFixed p = 0.3333...,  N = {N:,} samples\n")

    p_test = torch.full((N,), 1.0 / 3.0)

    print(f"{'K':>4s}  {'Theor. bound':>14s}  {'Empirical P(1)':>14s}  {'Error':>10s}")
    print("-" * 48)

    for K in [4, 8, 12, 16, 20, 24]:
        net_k = StochasticBernoulliNetwork(K=K)
        with torch.no_grad():
            outputs = net_k(p_test)
        empirical = outputs.mean().item()
        error = empirical - (1.0 / 3.0)
        bound = 2 ** (-K)
        print(f"{K:4d}  {bound:14.2e}  {empirical:14.6f}  {error:+10.6f}")


if __name__ == "__main__":
    main()
