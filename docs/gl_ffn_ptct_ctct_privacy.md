# GL FFN ReLU Polynomial Privacy Modes

This note documents the ReLU polynomial approximation policy for the GL-scheme
Transformer FFN component `512 -> 2048 -> 512`.

## FFN Computation

For input batch `X`, first-layer weights `W1`, first-layer bias `b1`,
activation polynomial `P`, second-layer weights `W2`, and second-layer bias
`b2`, the FFN component is:

```text
Z1 = X W1 + b1
A  = P(Z1)
Y  = A W2 + b2
```

## pt-ct Inference

In this repository, pt-ct means the model is plaintext and the input is
ciphertext. Model privacy is not the goal in this mode.

| Quantity | Status |
| --- | --- |
| `X` | ciphertext |
| `W1` | plaintext |
| `b1` | plaintext |
| `Z1 = XW1 + b1` | ciphertext |
| `A = P(Z1)` | ciphertext |
| `W2` | plaintext |
| `b2` | plaintext |
| polynomial coefficients | plaintext public auxiliary parameters |

pt-ct can use empirical LS as the default because the model is already
plaintext / not protected in this mode. Empirical coefficients are
model/data-dependent because they are fit against the empirical distribution of
`z1 = XW1 + b1`, but this does not add a meaningful model privacy risk under
the pt-ct assumption.

## ct-ct Inference

In this repository, ct-ct means both model weights and inputs are ciphertexts.
This is the mode used when making model privacy claims.

| Quantity | Status |
| --- | --- |
| `X` | ciphertext |
| `W1` | ciphertext |
| `b1` | ciphertext or encrypted/plain encoded bias depending on implementation |
| `Z1 = XW1 + b1` | ciphertext |
| `A = P(Z1)` | ciphertext |
| `W2` | ciphertext |
| `b2` | ciphertext or encrypted/plain encoded bias depending on implementation |
| polynomial coefficients | plaintext public auxiliary parameters |

The ct-ct recommended default is `uniform_ls_degree8` with a fixed public
radius. Its coefficients do not depend on the model or calibration
distribution, and the radius is fixed by public configuration rather than by an
empirical quantile of `Z1`.

## ct-ct Recommended Polynomial

The recommended ct-ct default is a public fixed uniform-LS degree-8 polynomial
on a fixed interval `[-R, R]`. This improves accuracy over the FHE-aware sparse
variant while still avoiding model/data-dependent coefficients or radius.

The FHE-aware sparse degree-8 variant remains useful as a lower-cost comparison
point. It has the form:

```text
P(x) = a0 + 0.5*x + a2*x^2 + a4*x^4 + a8*x^8
```

This uses the identity:

```text
ReLU(x) = 0.5*x + 0.5*abs(x)
```

The odd component `0.5*x` is fixed, and the even component `0.5*abs(x)` is fit
using powers `{0, 2, 4, 8}`. The active powers are FHE-aware:

```text
x2 = x*x
x4 = x2*x2
x8 = x4*x4
P(x) = a0 + 0.5*x + a2*x2 + a4*x4 + a8*x8
```

This sparse variant requires three ciphertext Hadamard multiplications for the
activation powers and multiplicative depth three.

The full `uniform_ls_degree8` polynomial may include an `x^6` term. In that
case the estimated ct-ct evaluation plan uses:

```text
x2 = x*x
x4 = x2*x2
x8 = x4*x4
x6 = x4*x2
```

This is estimated as four ciphertext Hadamard multiplications and
multiplicative depth three.

## Model-Dependent Options in ct-ct

ct-ct mode does not completely forbid empirical LS, empirical radius, or
per-hidden fits. They are useful for experiments and comparisons.

However, they are not the recommended model-private default. Coefficients or
radius values may reveal statistics of:

```text
z1 = XW1 + b1
```

This may weaken model privacy claims. When ct-ct uses empirical LS, empirical
radius, downstream-weighted fits, or per-hidden fits, scripts should emit a
warning. These modes should be described as experimental model/data-dependent
auxiliary-parameter settings, not as the recommended model-private default.

## c0 Bias Absorption

For a global constant coefficient `c0`, the second-layer contribution is:

```text
(c0 * 1) W2
```

In pt-ct, `W2` is plaintext, so this contribution can potentially be folded
into `b2` as a plaintext bias update.

In ct-ct, `W2` is ciphertext, so `c0 * W2` is model-dependent and cannot be
absorbed into a plaintext bias without changing the privacy story. It can
theoretically be handled as an encrypted bias update, but it is usually treated
as part of the encrypted computation.

## Encrypting Polynomial Coefficients

Encrypting polynomial coefficients is possible, but it changes plaintext
coefficient multiplication into ciphertext-ciphertext multiplication. That
increases cost, consumes more noise budget, and raises multiplicative depth.

For this reason, ct-ct inference should normally use public fixed coefficients,
especially `uniform_ls_degree8` with a fixed public radius. Use
`public_sparse_degree8` when the extra `x^6` multiplication in full degree-8 is
too expensive.
