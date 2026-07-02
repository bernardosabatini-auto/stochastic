# Stochastic Synapse Network: Bernoulli(p) Sampler

## Problem

Design a neural network with stochastic synapses that takes a scalar input $p \in [0, 1]$ and produces an output of 1 with probability $p$ and 0 with probability $1 - p$. **No property of any neuron or synapse may be a function of the input** — all weights, thresholds, and transmission probabilities must be fixed constants.

## Architecture

The network uses a **uniform random number generator + comparator** design:

1. **K bias neurons** output a constant value of 1.
2. **K stochastic synapses** (each with fixed transmission probability $q = 1/2$) independently transmit or block the bias signal, producing random bits $b_i \in \{0, 1\}$.
3. A **summation neuron** computes a K-bit uniform random number: $U = \sum_{i=1}^{K} b_i \cdot 2^{-i}$, using deterministic synapses with fixed weights $w_i = 2^{-i}$.
4. An **output neuron** receives $p$ (weight $+1$) and $U$ (weight $-1$), and fires if $p - U > 0$.

```
Bias neurons (always 1)        Input neuron (p)
  |   |   |  ...  |                 |
  S1  S2  S3 ... SK                |  (deterministic, weight +1)
  |   |   |  ...  |                 |
  b1  b2  b3 ... bK                |
   \   \   \ ... /                  |
   w1  w2  wK                      |
     \   \ ... /                    |
      Summation (U)                 |
           |                        |
           | (weight -1)            |
            \                      /
             Output neuron: Heaviside(p - U)
```

**All parameters are fixed constants.** The only role of the input $p$ is as a signal flowing through the network.

## Mathematical Derivation

Each stochastic synapse transmits independently with probability $1/2$. The summation neuron computes:

$$U = \sum_{i=1}^{K} b_i \cdot 2^{-i}$$

$U$ is uniformly distributed over the set $\{j \cdot 2^{-K} : j = 0, 1, \ldots, 2^K - 1\}$, with each value having probability $2^{-K}$.

The output neuron fires when $p > U$:

$$P(\text{output} = 1) = P(U < p) = \frac{\lfloor p \cdot 2^K \rfloor}{2^K}$$

**Error bound:** $|P(\text{output} = 1) - p| < 2^{-K}$

**Boundary cases:**
- $p = 0$: Since $U \geq 0$ always, the output is always 0.
- $p = 1$: Since $U \leq 1 - 2^{-K} < 1$ always, the output is always 1.

With $K = 16$ bits, the maximum systematic error is $< 1.5 \times 10^{-5}$, far below the statistical noise from finite sampling.

## Results

![Performance](figures/performance.png)

**Panel A:** Empirical output probability vs input $p$ for $K = 16$ with 200,000 samples per point. The empirical values fall precisely on the ideal line $P(\text{output}=1) = p$.

**Panel B:** Absolute error $|P(\text{output}=1) - p|$ as a function of $p$ for $K = 4, 8, 12, 16$. Larger $K$ reduces the systematic error floor. The residual fluctuations at high $K$ are sampling noise ($\sim 1/\sqrt{N}$).

**Panel C:** Maximum absolute error across all tested $p$ values as a function of $K$. The empirical errors track the theoretical bound $2^{-K}$ until they are dominated by sampling noise (around $K = 12$ for $N = 200{,}000$).

## Files

| File | Description |
|------|-------------|
| `stochastic_network.py` | Core network implementation (PyTorch) |
| `demo.py` | Quick validation script with printed results |
| `generate_figures.py` | Script to reproduce the figure above |
