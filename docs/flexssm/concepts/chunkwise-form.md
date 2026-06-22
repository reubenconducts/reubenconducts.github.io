---
title: The Chunkwise Form
description: How an admissible recurrence becomes intra-chunk dense matmuls plus a low-rank inter-chunk carry — semiseparability, the WY/UT transform, the segsum decay mask, and the phase spine.
---

# {{ $frontmatter.title }}

The chunkwise form is the algorithm every fast linear-attention / SSM kernel runs, and the reason FlexSSM can offer one authoring surface for the whole family: GLA, Mamba-2/SSD, DeltaNet, GDN, KDA all run the *same* chunkwise backbone, differing only in which structural pieces they switch on. This page is the algorithm and the structure that makes it cheap.

## The idea: blocks, not steps

A naive recurrence is sequential — $L$ dependent steps. The chunkwise form cuts the sequence into chunks of size $C$ and turns the work into two pieces that are both matmul-rich:

- **intra-chunk:** within each chunk, the token mixing is a dense $C \times C$ matrix applied to the chunk's values — independent across chunks, parallel, pure GEMM;
- **inter-chunk:** chunks communicate only through a **carried boundary state** $S$, a low-rank summary that a single sequential scan threads from one chunk to the next.

The structure that guarantees this split is *semiseparability* of the materialized mixing matrix.

## Semiseparability

Unrolling $S_t = A_t S_{t-1} + B_t$, $o_t = C_t S_t$ gives $o = M u$ with a lower-triangular token-mixing matrix $M[t,s] = C_t (A_t \cdots A_{s+1}) B_s$ for $s \le t$. Every strictly-below-diagonal block of $M$ factors through the $d$-dimensional state — which bounds the rank of every off-diagonal block:

::: definition Semiseparable matrix
A lower-triangular matrix $M$ is **$d$-semiseparable** when every block strictly below the diagonal has rank $\le d$ — equivalently, when each such block factors as $M[t,s] = C_t\,\Phi(t,s)\,B_s$ with $\Phi(t,s) = A_t \cdots A_{s+1}$ a $d \times d$ cocycle.

For an affine-in-state recurrence this holds **unconditionally**, for any $A_t$: the off-diagonal coupling is mediated entirely by the $d$-dimensional state. It is the State-Space-Duality (Mamba-2) observation, stated for general transitions.
:::

Semiseparability is what makes $Mu$ a *structured* fast matvec instead of a dense $O(L^2)$ one. Blocked into chunks, it splits exactly into the diagonal (intra-chunk) and off-diagonal (inter-chunk) pieces above:

::: definition The chunkwise form
Partition the sequence into chunks $c$ of size $C$, with chunk transition $T_c = \prod_{t \in c} A_t$. The chunkwise algorithm computes $o = Mu$ as:

- **diagonal blocks (intra-chunk):** a $C \times C$ lower-triangular mixing of each chunk's inputs against itself, using the within-chunk cumulative products $A_{t:s+1}$;
- **off-diagonal blocks (inter-chunk):** a rank-$\le d$ contribution summarized by the carried boundary state, threaded by the affine scan $S_c = T_c\, S_{c-1} + (\text{drive})$.

It is "cheap" — small-carry and matmul-rich — exactly when the boundary carry is low-dimensional and the within-chunk mixing reads off without a heavy solve.
:::

## Two intra-chunk operators

The decisive way variants differ is in the *middle* of the chunk — how the within-chunk $C \times C$ mixing is built. There are two operators, and which one you get is governed entirely by whether the transition has a low-rank (delta) factor. This is what lets one kernel serve both families: it is a compile-time switch, not two kernel families.

### Diagonal family — the segsum decay mask

When the transition is purely diagonal/scalar (linear attention, RetNet, GLA, Mamba-2/SSD), the within-chunk system is **the identity** — there is no solve. The intra-chunk mixing is a one-shot elementwise **decay mask**:

$$
L = \exp\big(\operatorname{segsum}(\Delta \cdot a)\big),
$$

a causal, decay-weighted $C \times C$ matrix applied elementwise (`segsum` is the segmented cumulative sum of the per-step log-decay). In the reference, the universal substrate score is exactly this masked inner product,

$$
A_{qk}[i,j] = \sum_c q_i[c]\, k_j[c]\, \exp\!\big(\mathrm{cs}_i[c] - \mathrm{cs}_j[c]\big), \quad j \le i,
$$

where $\mathrm{cs}$ is the within-chunk inclusive log-decay cumsum. No inverse, no triangular solve — just GEMMs and a mask.

### Delta family — the WY/UT transform

A rank-$r$ *additive* perturbation of the transition (the delta term $I - \beta k k^\top$ and its relatives — DeltaNet, GDN, KDA, RWKV-7) couples tokens *within* a chunk beyond the diagonal mask. That coupling induces a chunk-local **$C \cdot r$ triangular system** that must be solved:

$$
A_{ab} \leftarrow (I - \operatorname{tril}(\cdot))^{-1},
$$

the **WY / UT transform** — invert $(I + \operatorname{tril}(\beta K K^\top))$ by forward substitution, then build the WY pseudo-value representation. In the production kernels this is one hierarchical blocked triangular inverse ($8{\times}8 \to 16{\times}16 \to 32{\times}32 \to 64{\times}64$ Schur complements), and it is the single most-reused primitive across the delta family — GDN and KDA implement the *same* algorithm. FlexSSM makes it one shared, optional primitive rather than per-variant code.

The reframing that drives the whole backbone: the inverse is not a fork *between* kernels — it is one **optional phase**. When the transition is purely diagonal the within-chunk system is the identity and the phase compiles out.

## The phase spine

The chunkwise algorithm runs as a fixed pipeline of phases. Every variant runs the same spine; structural primitives parameterize each phase, and the only phase that appears or disappears is the solve. In the reference (`ChunkwiseSSMSkeleton`, `StructuralPrimitive`) the spine is:

| Phase | Name | What it does | Present when |
|---|---|---|---|
| 0 | **PREP** | feature map; decay log-cumsum (+ phase cumsum → RoPE); drive blend; q-scale | always |
| 1 | **SCORE** | build intra-chunk matrices: $A_{qk}$ always; $A_{qb}/A_{ab}/A_{ak}$ if delta; decay-masked | always |
| 2 | **SOLVE** | UT-transform inverse $A_{ab} \leftarrow (I - \operatorname{tril})^{-1}$ + pseudo-values; or iterative CG | **iff** low-rank / solver |
| 3 | **STATE** | recurrence $S \leftarrow \text{decay}\cdot S + (k\cdot\text{decay})^\top v\ [+\ \text{rank-}R / \beta\ \text{terms}]$ | always |
| 4 | **OUTPUT** | $o = A_{qk} v + A_{qb} v_2 + (q\cdot e^{\mathrm{cumsum}}) S$; +D residual; gate / norm; store | always |

The skeleton owns the **universal substrate** — the irreducible $q \cdot k^\top \cdot v$ linear attention every variant shares (the $A_{qk}$ score, the $A_{qk} v$ intra-chunk output, the inter-chunk read $(q\cdot\text{read})\,S$, and the $k$-drive write $(k\cdot\text{drive})^\top v$ with its decay carry). Each `StructuralPrimitive` overrides only the phase hooks its structure needs — `prep`, `contribute_intra`, `solve_spec`/`contribute_solve`, `state_update`, `readout` — and the rest default to no-ops, so primitives compose by the skeleton calling every hook in phase order. A decay primitive supplies the cumsum factors that scale the substrate; the low-rank primitive adds intra-chunk score terms and a Phase-2 solve.

On the warp-specialized Blackwell kernel this same spine refines into nine `const_expr`-guarded emit hooks across the warp roles, so absent primitives cost zero instructions and absent phases vanish from the compiled kernel. The kernel-side story is [The Phase Spine](../kernel/phase-spine.md).

## Why one backbone

Because the chunkwise form factors into (a) a shared substrate, (b) a decay mask *or* a triangular solve as one optional phase, and (c) a low-rank carry, the entire admissible family is one algorithm with a handful of switches. SSD (Mamba-2), GDN, and KDA — three independently-authored production kernels — converge on this same structure; KDA is literally a fork of the SSD backbone plus the triangular inverse and per-channel gating. That convergence is the empirical evidence that the backbone is real, not aspirational.

## Next steps

- **[Admissibility](./admissibility.md)** — which recurrences earn this cheap form, and the carry/solve cost axes.
- **[Composability](./composability.md)** — which structural primitives fuse and which conflict.
- **[The Phase Spine](../kernel/phase-spine.md)** — how the five phases become Blackwell emit hooks.
- **[The Derivation Stack](../kernel/derivation-stack.md)** — the layered descent from contract to kernel.
