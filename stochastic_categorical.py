"""
Stochastic Synapse Network: Categorical Sampler (Gumbel-Max)
=============================================================

Extends the Bernoulli sampler to the categorical case. Takes k input logits
and produces a one-hot k-vector, where category i is selected with probability
proportional to exp(logit_i) (i.e., softmax probabilities).

NO neuron or synapse property is a function of the input. All weights,
transmission probabilities, and activation functions are fixed constants.

Architecture: Gumbel-Max Trick
------------------------------
The Gumbel-max trick states that if G_1, ..., G_k are i.i.d. Gumbel(0,1)
random variables, then:

    argmax_i (logit_i + G_i)  ~  Categorical(softmax(logits))

This avoids computing softmax entirely. The network:

1. Generates k independent uniform random numbers U_1, ..., U_k using
   stochastic synapses (same mechanism as the Bernoulli network).
2. Transforms each U_i to Gumbel noise via neurons with fixed activation
   functions: G_i = -log(-log(U_i)).
3. Adds each G_i to the corresponding input logit (fixed weight +1 synapses).
4. A winner-take-all (argmax) layer selects the maximum, producing a one-hot
   output vector.

Network diagram (for each category i):

    K bias neurons (always 1)        Input logit_i
      |   |  ...  |                       |
      S1  S2 ... SK  (stochastic, q=0.5)  |
      |   |  ...  |                       |
      b1  b2 ... bK                       |
       \\  \\ ... /                        |
       w1 w2  wK  (weights 2^{-j})        |  (weight +1)
         \\ ... /                          |
       Summation → U_i                    |
            |                             |
       -log(-log(·))  (fixed activation)  |
            |                             |
            G_i                           |
             \\                           /
              Addition → logit_i + G_i
                    |
                    v
            [Winner-take-all across all k categories]
                    |
                    v
              One-hot output

Components (all properties are FIXED constants):
    - k×K bias neurons:           always output 1
    - k×K stochastic synapses:    transmission probability q = 0.5
    - k×K weighted synapses:      deterministic, weight w_j = 2^{-j}
    - k summation neurons:        linear sum → U_i
    - k Gumbel neurons:           fixed activation f(x) = -log(-log(x))
    - k addition neurons:         sum of logit_i and G_i
    - 1 winner-take-all layer:    argmax (fixed competitive inhibition)

Mathematical derivation
-----------------------
Each U_i = Σ_{j=1}^{K} b_{ij} · 2^{-j}, where b_{ij} ~ Bernoulli(1/2) are
independent. As K → ∞, U_i → Uniform(0,1).

The CDF of a standard Gumbel distribution is F(x) = exp(-exp(-x)). The inverse
CDF (quantile function) is F^{-1}(u) = -log(-log(u)). Therefore:

    G_i = -log(-log(U_i)) ~ Gumbel(0, 1)

By the Gumbel-max theorem:

    P(argmax_i(logit_i + G_i) = j) = exp(logit_j) / Σ_i exp(logit_i)
                                    = softmax(logits)_j

This holds exactly for continuous U_i. With K-bit discretization, the error
in each U_i is < 2^{-K}, and the resulting error in category probabilities
vanishes as K → ∞.
"""

import torch
import torch.nn as nn

from stochastic_network import StochasticSynapse


class StochasticCategoricalNetwork(nn.Module):
    """Neural network that samples from a categorical distribution using stochastic synapses.

    Takes k logits as input, outputs a one-hot k-vector where category i is
    selected with probability softmax(logits)_i. Uses the Gumbel-max trick
    with stochastic synapses generating the random Gumbel noise.

    All internal parameters are fixed constants independent of the input.

    Args:
        k: Number of categories.
        K: Number of random bits per category for uniform approximation.
           Precision scales as 2^{-K}.
    """

    def __init__(self, k: int, K: int = 16):
        super().__init__()
        self.k = k
        self.K = K

        # Stochastic synapses: fixed transmission probability 1/2
        self.stochastic_synapses = StochasticSynapse(q=0.5)

        # Deterministic weights for binary expansion: 2^{-1}, 2^{-2}, ..., 2^{-K}
        self.register_buffer("bit_weights", 2.0 ** (-torch.arange(1, K + 1).float()))

        # Fixed bias for summation neurons: shift U away from 0 and 1
        # U_shifted = (U + 2^{-(K+1)}) maps [0, 1-2^{-K}] → [ε, 1-ε]
        # This is a fixed additive bias, not a function of input
        self.register_buffer("u_bias", torch.tensor(2.0 ** (-(K + 1))))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Forward pass: produces categorical samples as one-hot vectors.

        Args:
            logits: Input tensor of shape (batch_size, k) — unnormalized
                    log-probabilities for each category.

        Returns:
            Tensor of shape (batch_size, k) — one-hot vectors where exactly
            one element per row is 1, selected with probability softmax(logits).
        """
        batch_size = logits.shape[0]

        # --- Layer 1: Bias neurons (constant output = 1) ---
        # One set of K bias neurons per category
        bias = torch.ones(batch_size, self.k, self.K, device=logits.device)

        # --- Stochastic synapses: each transmits 1 with prob 0.5, else 0 ---
        bits = self.stochastic_synapses(bias)  # (batch_size, k, K)

        # --- Weighted synapses + summation neurons: U_i = Σ b_{ij} · 2^{-j} ---
        U = (bits * self.bit_weights).sum(dim=-1)  # (batch_size, k)

        # --- Fixed bias shift to avoid log(0) ---
        U = U + self.u_bias  # (batch_size, k)

        # --- Gumbel neurons: fixed activation f(x) = -log(-log(x)) ---
        G = -torch.log(-torch.log(U))  # (batch_size, k)

        # --- Addition neurons: logit_i + G_i (weight +1 on both inputs) ---
        perturbed = logits + G  # (batch_size, k)

        # --- Winner-take-all layer: argmax → one-hot ---
        idx = perturbed.argmax(dim=-1)  # (batch_size,)
        one_hot = torch.zeros_like(logits)
        one_hot.scatter_(1, idx.unsqueeze(1), 1.0)

        return one_hot
