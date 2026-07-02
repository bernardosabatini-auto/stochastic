"""
Stochastic Synapse Network: Bernoulli(p) Sampler
=================================================

A neural network with stochastic synapses that takes a scalar input p ∈ [0, 1]
and produces an output of 1 with probability p and 0 with probability 1 − p.

Crucially, NO neuron or synapse property is a function of the input. All weights,
thresholds, and transmission probabilities are fixed constants.

Architecture
------------
The network generates a K-bit uniform random number U ∈ [0, 1) using stochastic
synapses, then compares it against the input p:

    output = 1   if  p > U
             0   otherwise

Since P(U < p) = p, this produces a Bernoulli(p) sample.

Network diagram:

    Bias neurons (always 1)        Input neuron (p)
      |   |   |  ...  |                 |
      S₁  S₂  S₃ ... Sₖ               |  (deterministic, weight +1)
      |   |   |  ...  |                 |
      b₁  b₂  b₃ ... bₖ               |
       \\   \\   \\ ... /                |
        w₁  w₂  wₖ                     |
         \\   \\ ... /                   |
          Summation (U)                 |
               |                        |
               | (weight −1)            |
                \\                      /
                 \\                    /
                  Output neuron: Heaviside(p − U)

Components (all properties are FIXED constants):
    - K bias neurons:          always output 1
    - K stochastic synapses:   transmission probability q = 0.5
    - K bit neurons:           identity (pass-through)
    - K weighted synapses:     deterministic, weight wᵢ = 2⁻ⁱ
    - 1 summation neuron:      linear sum of inputs → U
    - 1 input→output synapse:  deterministic, weight +1
    - 1 U→output synapse:      deterministic, weight −1
    - 1 output neuron:         Heaviside step function (threshold at 0)

Mathematical derivation
-----------------------
Each stochastic synapse transmits independently with probability ½, producing
a random bit bᵢ ∈ {0, 1}. The summation neuron computes:

    U = Σᵢ₌₁ᴷ bᵢ · 2⁻ⁱ

U is uniformly distributed over {j · 2⁻ᴷ : j = 0, 1, …, 2ᴷ − 1}, with each
value having probability 2⁻ᴷ.

The output neuron fires when p − U > 0, i.e., when p > U:

    P(output = 1) = P(U < p)
                   = |{j : j · 2⁻ᴷ < p}| · 2⁻ᴷ
                   = floor(p · 2ᴷ) / 2ᴷ

Error bound:  |P(output = 1) − p| < 2⁻ᴷ

Boundary cases:
    p = 0  →  U ≥ 0 always        →  output = 0 always  ✓
    p = 1  →  U ≤ 1 − 2⁻ᴷ < 1    →  output = 1 always  ✓

With K = 32, the maximum error is less than 2.3 × 10⁻¹⁰.
"""

import torch
import torch.nn as nn


class StochasticSynapse(nn.Module):
    """A synapse that transmits its input with a fixed probability q, else blocks (outputs 0).

    Properties:
        q (float): Transmission probability. Fixed at construction, never changes.
    """

    def __init__(self, q: float = 0.5):
        super().__init__()
        self.q = q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (torch.rand_like(x) < self.q).float()
        return x * mask


class StochasticBernoulliNetwork(nn.Module):
    """Neural network that maps input p to a Bernoulli(p) sample using stochastic synapses.

    All internal parameters (synapse probabilities, weights, thresholds) are fixed
    constants that do not depend on the input.

    Args:
        K: Number of random bits used to approximate U ~ Uniform(0,1).
           Precision of the output probability is 2⁻ᴷ.
    """

    def __init__(self, K: int = 16):
        super().__init__()
        self.K = K

        # Stochastic synapses: fixed transmission probability 1/2
        self.stochastic_synapses = StochasticSynapse(q=0.5)

        # Deterministic weights for binary expansion: 2⁻¹, 2⁻², ..., 2⁻ᴷ
        self.register_buffer("bit_weights", 2.0 ** (-torch.arange(1, K + 1).float()))

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        """Forward pass: produces Bernoulli(p) samples.

        Args:
            p: Input tensor of shape (batch_size,) with values in [0, 1].

        Returns:
            Tensor of shape (batch_size,) with values in {0, 1},
            where each element is 1 with probability ≈ p.
        """
        batch_size = p.shape[0]

        # --- Layer 1: Bias neurons (constant output = 1) ---
        bias = torch.ones(batch_size, self.K, device=p.device)

        # --- Stochastic synapses: each transmits 1 with prob 0.5, else 0 ---
        bits = self.stochastic_synapses(bias)  # shape: (batch_size, K)

        # --- Weighted synapses + summation neuron: U = Σ bᵢ · 2⁻ⁱ ---
        U = (bits * self.bit_weights).sum(dim=-1)  # shape: (batch_size,)

        # --- Output neuron: Heaviside(p - U) ---
        #   Receives p with weight +1 and U with weight -1
        #   Fires if p - U > 0
        output = (p > U).float()

        return output
