# Stochastic Synapse Network: Categorical Sampler

## Problem

Extend the Bernoulli stochastic synapse network to the **categorical** case: given $k$ input logits, output a one-hot $k$-vector where category $i$ is selected with probability $\text{softmax}(\text{logits})_i$. As before, **no property of any neuron or synapse may depend on the input**.

## Architecture: Gumbel-Max Trick

The network exploits the **Gumbel-max theorem**: if $G_1, \ldots, G_k$ are i.i.d. standard Gumbel random variables, then

$$\text{argmax}_i \left( \text{logit}_i + G_i \right) \sim \text{Categorical}\!\left(\text{softmax}(\text{logits})\right)$$

This avoids computing softmax entirely. The sampling reduces to adding noise and taking an argmax — both implementable with fixed-property neurons and stochastic synapses.

### Network Diagram (per category $i$)

```
K bias neurons (always 1)        Input logit_i
  |   |  ...  |                       |
  S1  S2 ... SK  (stochastic, q=0.5)  |
  |   |  ...  |                       |
  b1  b2 ... bK                       |
   \   \ ... /                        |
  w1  w2  wK  (weights 2^{-j})        |  (weight +1)
    \  \ ... /                         |
   Summation → U_i                    |
        |                             |
   -log(-log(·))  (fixed activation)  |
        |                             |
        G_i                           |
         \                           /
          Addition → logit_i + G_i
                |
                v
        [Winner-take-all across all k categories]
                |
                v
          One-hot output
```

### Components (all fixed constants)

| Component | Count | Fixed Properties |
|-----------|-------|-----------------|
| Bias neurons | $k \times K$ | Always output 1 |
| Stochastic synapses | $k \times K$ | Transmission probability $q = 0.5$ |
| Weighted synapses | $k \times K$ | Deterministic, weight $w_j = 2^{-j}$ |
| Summation neurons | $k$ | Linear sum $\to U_i$ |
| Gumbel neurons | $k$ | Fixed activation $f(x) = -\log(-\log(x))$ |
| Addition neurons | $k$ | Sum of two inputs (weights $+1$) |
| Winner-take-all layer | 1 | Argmax (competitive inhibition) |

## Mathematical Derivation

### Step 1: Uniform random generation

For each category $i$, $K$ stochastic synapses independently transmit or block a constant-1 signal with probability $\frac{1}{2}$. The summation neuron computes:

$$U_i = \sum_{j=1}^{K} b_{ij} \cdot 2^{-j}, \quad b_{ij} \sim \text{Bernoulli}(1/2)$$

As $K \to \infty$, $U_i \to \text{Uniform}(0, 1)$.

### Step 2: Gumbel transform

The standard Gumbel CDF is $F(x) = e^{-e^{-x}}$, so its inverse (quantile function) is:

$$F^{-1}(u) = -\log(-\log(u))$$

Applying this fixed activation function to each $U_i$ yields $G_i \sim \text{Gumbel}(0, 1)$.

### Step 3: Gumbel-max theorem

$$P\!\left(\text{argmax}_i(\text{logit}_i + G_i) = j\right) = \frac{e^{\text{logit}_j}}{\sum_i e^{\text{logit}_i}} = \text{softmax}(\text{logits})_j$$

**Proof sketch**: The CDF of $\text{logit}_i + G_i$ is $\exp(-\exp(-x + \text{logit}_i))$. The probability that category $j$ wins is:

$$P(j \text{ wins}) = \int_{-\infty}^{\infty} e^{-(x - \text{logit}_j)} \exp\!\left(-\sum_i e^{-(x - \text{logit}_i)}\right) dx = \frac{e^{\text{logit}_j}}{\sum_i e^{\text{logit}_i}}$$

### Error analysis

With $K$-bit uniform approximation, each $U_i$ has discretization error $< 2^{-K}$, introducing a small bias in the Gumbel samples. The total variation distance between the empirical and true categorical distribution vanishes as $K \to \infty$. With $K = 16$, the systematic error is negligible compared to sampling noise.

## Results

![Categorical Performance](figures/categorical_performance.png)

**Panel A**: Empirical vs expected (softmax) probabilities for $k = 5$ categories with bell-shaped logits $[1, 2, 3, 2, 1]$. Blue bars show the softmax target; orange bars show empirical frequencies from 200,000 samples. The match is near-perfect.

**Panel B**: Same comparison for $k = 10$ categories with linearly increasing logits $[0, 1, \ldots, 9]$, spanning three orders of magnitude in probability. The network accurately reproduces the full dynamic range.

**Panel C**: Total variation distance between empirical and expected distributions as a function of precision $K$, for $k = 3, 5, 10$. The systematic error decreases with $K$ until dominated by sampling noise ($\sim 1/\sqrt{N}$) around $K = 12\text{--}14$.

**Panel D**: Scatter plot of empirical vs expected probabilities across 40 random logit configurations ($k = 5$). All 200 probability values ($40 \times 5$) fall tightly along the identity line, confirming unbiased sampling across diverse inputs.

## Files

| File | Description |
|------|-------------|
| `stochastic_categorical.py` | Categorical network implementation (Gumbel-max) |
| `demo_categorical.py` | Validation script with printed results |
| `generate_figures_categorical.py` | Script to reproduce the figure above |
