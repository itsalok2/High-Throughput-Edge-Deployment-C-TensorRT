# Tutorial on KL Divergence

Welcome to this tutorial on **Kullback-Leibler (KL) Divergence**. In this guide, we will explore what KL divergence is and walk through the step-by-step derivation of its formulation.

---

## 1. Introduction & Setup

Simply put, for a given random variable, **KL divergence** quantifies the difference between two probability distributions. This measure of difference is essential when performing variational inference or when we want to represent a complex distribution using a simpler one.

Let $X$ be our random variable, and let $P$ and $Q$ be the two probability distributions we want to compare:
* $P$ is parameterized by $\theta$.
* $Q$ is parameterized by $\phi$.

> **Note:** KL divergence does **not** require $P$ and $Q$ to be the same type of distribution. For example, $P$ could be a Student's t-distribution (with 3 parameters) and $Q$ could be a Normal distribution (with 2 parameters).

---

## 2. Likelihoods and Log-Likelihood Ratio

To compare $P$ and $Q$, we can compute the probability (or likelihood) of a specific state $x_1$ under both distributions. 

Most of the time, these probabilities are very small numbers. When multiplied together, small numbers can easily cause numerical underflow (rounding to $0$). To prevent this, we generally compute the **log-likelihood** instead.

One way to understand how similar two entities are is by taking their difference:
$$\log P(x_1) - \log Q(x_1)$$
* If this subtraction results in $0$, it means $P$ and $Q$ are identical at that point.
* Otherwise, the residual number gives us a measure of dissimilarity.

Using the properties of logarithms, we can rewrite this subtraction as a fraction:
$$\log \left( \frac{P(x_1)}{Q(x_1)} \right)$$
* The fraction $\frac{P(x_1)}{Q(x_1)}$ is called the **likelihood ratio**.
* The entire expression including the logarithm is the **log-likelihood ratio**.

Generalizing this for any sample $x_i$, we get:
$$\log \left( \frac{P(x_i)}{Q(x_i)} \right)$$

---

## 3. Primer: Expected Value

The log-likelihood ratio gives us a measure of dissimilarity for a *single* sample. However, we want a single number that tells us the difference **on average** between $P$ and $Q$. 

With random variables, rather than a simple average, we think in terms of the **expected value** (or central tendency). Because different states have different probabilities of occurrence, samples with higher chances of occurring should contribute more to the average. This is a **weighted average**.

* **Discrete Random Variable:**
  $$E[X] = \sum_{x} x \cdot P(x)$$

* **Function of a Discrete Random Variable:**
  $$E[f(X)] = \sum_{x} f(x) \cdot P(x)$$

* **Continuous Random Variable (replacing summation with an integral):**
  $$E[f(X)] = \int_{-\infty}^{\infty} f(x) P(x) \, dx$$

---

## 4. Deriving KL Divergence

The log-likelihood ratio is simply a function of a random variable. To find its expected value, we weight it by the probability of the sample, $P(x_i)$, and sum (or integrate) over all possible states. 

This expected value of the log-likelihood ratio **is** the KL divergence:

### Discrete Form
$$D_{KL}(P \parallel Q) = \sum_{x} P(x) \log \left( \frac{P(x)}{Q(x)} \right) = E_{X \sim P} \left[ \log \left( \frac{P(X)}{Q(X)} \right) \right]$$

### Continuous Form
$$D_{KL}(P \parallel Q) = \int_{-\infty}^{\infty} P(x) \log \left( \frac{P(x)}{Q(x)} \right) \, dx$$

---

## 5. Computational Challenge & Law of Large Numbers

A major difficulty with the formulations above is that computing the summation or integral from $-\infty$ to $\infty$ often leads to severe computational problems.

We can work around this using the **Law of Large Numbers**. This principle states that if we draw a very large number of samples ($N$), the arithmetic mean of those samples will approximate the expected value of the random variable:

$$D_{KL}(P \parallel Q) \approx \frac{1}{N} \sum_{i=1}^{N} \log \left( \frac{P(x_i)}{Q(x_i)} \right)$$

*(Where $x_i$ are sampled from $P$, and $N$ is sufficiently large. This approximation holds true for both discrete and continuous random variables.)*

---

## 6. Forward KL vs. Reverse KL (Asymmetry)

In the notation $D_{KL}(P \parallel Q)$, the **$D$** stands for divergence. Why do we call it a *divergence* instead of a *distance*?

Because it is **asymmetric**. Sampling from $P$ yields a different result than sampling from $Q$:
$$D_{KL}(P \parallel Q) \neq D_{KL}(Q \parallel P)$$

Depending on which distribution is your **reference** (usually $P$) and which is your **approximation** (usually $Q$), we have two distinct types of KL divergence:

| Type | Formula | Behavior | Common Use Cases |
| :--- | :--- | :--- | :--- |
| **Forward KL** | $D_{KL}(P \parallel Q)$ | **Mean-seeking** | Machine Learning, Cross-entropy loss in classification models (used indirectly). |
| **Reverse KL** | $D_{KL}(Q \parallel P)$ | **Mode-seeking** | Density estimation, Variational Inference. |

### Toy Example: Multimodal Distribution
Imagine a true distribution $P$ with two peaks (a mixture of two Gaussians) that we want to approximate using a single univariate Normal distribution $Q$:
* **Forward KL** tries to cover both peaks, placing the approximation $Q$ somewhere in the middle (**mean-seeking behavior**).
* **Reverse KL** zeroes in on just one of the peaks, ignoring the other (**mode-seeking behavior**).

In this toy example, Reverse KL is often preferred because it at least accurately captures one true mode of the distribution, whereas Forward KL places high probability mass in the low-probability valley between the two peaks.

---

## 7. Note on Information Theory

KL divergence is also frequently called **relative entropy**. That perspective comes from information theory, which requires a foundational understanding of **entropy** and **cross-entropy**. If you are interested in that viewpoint, keep an eye out for future tutorials or articles covering entropy in depth.