---
title: The Recurrence Model
description: The affine-in-state IR every authored recurrence becomes — the state law, the DPLR normal form, the four transition generators, and the three siblings that build it.
---

# {{ $frontmatter.title }}

Both authoring doors — the traced `@recurrence` and the declarative `build()` — produce the *same* object: a canonical **affine-in-state IR**. It is the single representation lowering consumes, and it is the executable form of the admissibility theory. This page is the anatomy of that IR.

## The state law

Every recurrence FlexSSM admits is a linear, input-dependent recurrence on a matrix state $S_t$:

$$
S_t = A_t\, S_{t-1} + B_t, \qquad o_t = C_t\, S_t.
$$

$A_t$ is the **transition** (a $d \times d$ map), $B_t$ is the **drive** (the input forcing term), and $C_t$ is the **readout**. The state $S_t \in \mathbb{R}^{d \times p}$ is a matrix, not a vector — that is what lets a single outer-product write store a key–value association.

The defining property — the one that separates this whole family from softmax attention — is that $S_t$ is **affine in $S_{t-1}$**: linear in the previous state, plus a state-independent drive. Gates, decays, and "delta" corrections are all just *how* $A_t$, $B_t$, $C_t$ are produced from the input $x_t$; none of them break linearity in the state.

::: definition Affine-in-state recurrence
A recurrence is **affine in state** when there exist input-dependent maps $A_t, B_t, C_t$ such that, for every $t$,
$$
S_t = A_t\, S_{t-1} + B_t, \qquad o_t = C_t\, S_t,
$$
where $A_t, B_t$ depend on the input but **not** on $S_{t-1}$, and the dependence of $S_t$ on $S_{t-1}$ is exactly the linear term $A_t S_{t-1}$.

The **update** must satisfy this; the **readout** need not. $C_t$ may be an arbitrary (even nonlinear) function of the input, and an arbitrary per-token post-readout transform may be applied to $o_t$ — both are faithful *by position*, applied identically by the reference and the lowering with no feedback into $S$. The one ridge/MesaNet exception, where the readout couples back through the state, is discussed in [Composability](./composability.md).
:::

Affine-in-state is exactly the condition that guarantees an efficient chunkwise form. The deeper question — *which* affine-in-state recurrences get a **cheap** one — is [Admissibility](./admissibility.md).

## The DPLR normal form

The IR does not admit an arbitrary $d \times d$ transition. It pins $A_t$ to the **diagonal-plus-low-rank (DPLR)** normal form — the form the validated reference primitives actually realize. Written on the *entering* state, one timestep is:

$$
S_t = \underbrace{\operatorname{diag}(e^{g_k^{(t)}})\, R(\theta_t)}_{\text{carry } (\mathbb{D} \circ \mathbb{R}\text{ot})}\, S_{t-1}
\;+\; \underbrace{\textstyle\sum_j w_t^{(j)}\big(a_t^{(j)\top} S_{t-1}\big)}_{\text{low-rank correction } (\mathbb{L}_r)}
\;+\; \underbrace{\textstyle\sum_r (s_t\, k_t^{(r)})\, v_t^{(r)\top}}_{\text{drive } B_t}.
$$

The carry is a (rotation $\circ$ diagonal) magnitude/phase map; the low-rank correction is an additive, bounded-rank perturbation applied to the pre-decay state; the drive is the rank-$R$ key–value write. The readout is $o_t = q_t^\top S_t$ (or a ridge solve, for MesaNet).

This DPLR form is the **frontend's target class** — transition families with a known cheap, matmul-rich chunkwise kernel. It is *not* the full set of recurrences that admit some chunkwise form (which is broader and only conjecturally characterized — see [Admissibility](./admissibility.md) and [The Characterization Theorem](../theory/characterization.md)).

## The four generators

$A_t$ is built from a small, closed vocabulary of **generators**, each chosen because it is product-closed and has a cheap, matmul-rich chunkwise form. There are four. Composing them spans most of the linear-attention literature.

::: definition The transition generators
| Generator | Form | Spectral domain | Literature it covers |
|---|---|---|---|
| **`Scalar`** | $a_t\, I$ — one decay shared across channels | real, nonneg | RetNet, Mamba-2 |
| **`Diagonal`** | $\operatorname{diag}(a_t)$ — per-channel log-decay | real, nonneg | GLA, RWKV-6, KDA |
| **`Rotation`** | $R(\theta_t)$ — block-orthogonal, realized as data-dependent RoPE | unit-complex | Mamba-3 |
| **`LowRank`** | additive $\sum_a \text{write}^{(a)}(\text{erase}^{(a)\top} S)$ | — | DeltaNet, GDN, KDA, RWKV-7 |

`Scalar` is the degenerate diagonal (one channel). `Rotation` carries phase; it commutes with the magnitude carry. `LowRank` is the additive "delta" correction: `erase` and `write` are tuples with one coefficient per stream, so its rank is the number of streams. Rank-1 covers the DeltaNet / GDN / KDA / RWKV-7 cluster; rank-$r$ is a single low-rank node with a joint $C \cdot r$ solve; setting `n_steps > 1` routes to a DeltaProduct sequence-expansion.
:::

A `LowRank` node also carries a `gated` flag: when set, the write is pre-scaled by a diagonal gate at lowering, giving the compositional $\mathbb{D} \circ (I + w\alpha^\top)$ form of Gated DeltaNet / KDA; left off, it is the additive DPLR correction. The full algebra — how these compose and what each costs in the kernel — is in [The Chunkwise Form](./chunkwise-form.md).

## The three siblings

The IR factors the recurrence into three pieces, one per slot of the state law. They are siblings, named for their roles in the dynamical-systems reading $S_t = A_t S_{t-1} + B_t$:

- **`Transition`** — the carry map $A_t$. Holds an optional diagonal (`Scalar` or `Diagonal`), an optional `Rotation`, and an optional additive `LowRank`. The rotation is the frame (phase) carry and commutes with the magnitude carry; the canonical layout is rotation outermost.
- **`Drive`** — the forcing term $B_t = \sum_r \text{stream}_r$, the sum of its rank-1 `DriveStream` summands. "Drive" is the dynamical-systems name; in the linear-attention papers it is the KV-write (the $k \otimes v$ outer product), in the SSM papers the $B_t x_t$ input projection. One stream is the substrate KV write; extra streams are MIMO drives or one-token-shifted convolution taps.
- **`Readout`** — the readout $C_t$. Either `LINEAR` — the universal $o_t = q_t^\top S_t$ inner product — or `RIDGE` — MesaNet's Gram-preconditioned solve $o_t = ((h_{kk} + \lambda I)^{-1} q_t)^\top h_{kv}$, which carries an auxiliary Gram state.

A `Solver` (none / triangular / iterative) is *derived* from this structure rather than authored: a `LowRank` correction induces a triangular (UT-transform) solve, a ridge readout induces an iterative (CG) solve, and a pure diagonal/scalar transition needs none. Drive convolution, feature maps, biases, and the output transform are config-direct extras that decorate the core without changing $A_t$'s structure — see [Authoring Extras](../authoring/extras.md).

## `CoeffRef` — the captured-buffer analogue

Inside the IR, a generator does not hold a tensor. It holds a **`CoeffRef`**: a named binding from an IR slot to a coefficient tensor that will be supplied at call time.

This is FlexSSM's analogue of FlexAttention's **captured buffer**. A `CoeffRef`'s `key` is the name of the argument your `@recurrence` function takes (and the `prim_inputs` key the reference reads); in the fused kernel, it becomes a TMA-loaded argument. It also carries a `role` (which slot it binds — `gate`, `angle`, `erase`, `write`, `query`, …), a symbolic `width` (checked against the actual tensor at lower time), and a `sign` folded into the bound tensor so that authoring `S - outer(...)` desugars cleanly.

So when you write `decay(gk)`, the IR records a `Diagonal` generator whose coefficient is `CoeffRef(key="gk", role="gate")` — a *symbol*, resolved to the real `gk` tensor only when you call the compiled recurrence. The structure is fixed at trace time; the numbers arrive later, exactly as a captured buffer does in FlexAttention.

## Next steps

- **[Admissibility](./admissibility.md)** — which recurrences get a *cheap* chunkwise form, and why the frontend rejects rather than mis-lowers.
- **[The Chunkwise Form](./chunkwise-form.md)** — how this IR becomes intra-chunk matmuls plus a low-rank inter-chunk carry.
- **[The Two Doors](../authoring/two-doors.md)** — the traced and declarative front doors that both produce this IR.
- **[DSL Reference](../authoring/dsl-reference.md)** — every op you can write inside `@recurrence`.
