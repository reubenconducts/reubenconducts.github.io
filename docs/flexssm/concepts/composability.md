---
title: Composability
description: Which structural mechanisms fuse into one recurrence and which conflict — the composability matrix, and the PSD-carry constraint as a worked rejection.
---

# {{ $frontmatter.title }}

The linear-attention literature is not ten unrelated architectures. It is a set of points in one composition space: $\text{compose}(\mathbb{S}, \mathbb{D}, \mathbb{R}\text{ot}, \mathbb{L}_r) \times \{\text{drive-rank}, \text{drive-conv}, \varphi, \text{solver}\}$ — the [four generators](./recurrence-model.md) crossed with the free non-transition axes. Composability is the question of *which* of those points are reachable: which mechanisms sit on orthogonal knobs and fuse into a single recurrence, and which contradict each other.

## The composability matrix

Reading ten linear-attention / SSM papers pairwise, every pair of methods lands in one of four relationships. Stacking splits two ways — **fuse** two innovations into *one* recurrence, or **interleave** them as *separate* layers — and layer-interleaving is universal (every method shares the $(B, T, D) \to (B, T, D)$ interface). The matrix records the *tightest* relationship achievable:

| Relationship | Symbol | Meaning |
|---|---|---|
| **subsumption** | ⊇ | one is a strict special case; "stacking" = just use the superset (gate-tying / zeroing a term recovers the parent) |
| **fuse** | ● | orthogonal knobs, mergeable into one token-mixer recurrence |
| **interleave-only** | ○ | both are complete mixers contesting the *same* knob; combine as alternating layers |
| **conflict** | ✗ | fusion breaks a concrete kernel assumption; the two still interleave fine |

The abbreviations: **M2** Mamba‑2 · **M3** Mamba‑3 · **GDN** Gated DeltaNet · **KDA** Kimi/KDA · **GD2** Gated DeltaNet‑2 · **R7** RWKV‑7 · **DF** DeltaFormer · **Ti** Titans · **LaCT** TTT‑done‑right · **Mesa** MesaNet. Every cell is at least ○ — all ten share the $(B, T, D) \to (B, T, D)$ interface, so any subset interleaves as hybrid layers — and the grid records the *tightest* relationship achievable:

|         | M2 | M3 | GDN | KDA | GD2 | R7 | DF | Ti | LaCT | Mesa |
|---------|----|----|-----|-----|-----|----|----|----|------|------|
| **M2**  | —  | ⊇  | ⊇   | ⊇   | ⊇   | ⊇  | ○  | ●  | ○    | ⊇    |
| **M3**  | ⊇  | —  | ●   | ●   | ●   | ●  | ○  | ●  | ○    | ✗    |
| **GDN** | ⊇  | ●  | —   | ⊇   | ⊇   | ⊇  | ●  | ●  | ○    | ○    |
| **KDA** | ⊇  | ●  | ⊇   | —   | ⊇   | ⊇  | ●  | ●  | ○    | ○    |
| **GD2** | ⊇  | ●  | ⊇   | ⊇   | —   | ○  | ●  | ●  | ○    | ○    |
| **R7**  | ⊇  | ●  | ⊇   | ⊇   | ○   | —  | ●  | ●  | ○    | ✗    |
| **DF**  | ○  | ○  | ●   | ●   | ●   | ●  | —  | ○  | ○    | ○    |
| **Ti**  | ●  | ●  | ●   | ●   | ●   | ●  | ○  | —  | ○    | ○    |
| **LaCT**| ○  | ○  | ○   | ○   | ○   | ○  | ○  | ○  | —    | ○    |
| **Mesa**| ⊇  | ✗  | ○   | ○   | ○   | ✗  | ○  | ○  | ○    | —    |

Reading it top to bottom traces the field's two moves: make $A_t$ more expressive (scalar·$I$ → diagonal → Householder → DPLR → rotation), and make the write $\Delta_t$ a better learner (Hebbian write → delta correction → gradient step → exact solve). The **subsumption spine** is `DeltaNet ⊂ GDN ⊂ KDA ⊂ GDN-2`, with `Mamba-2 ⊂` almost everything (set the delta term off) — each step is gate-tying, not new math. The **clean fuses** are the autogen differentiator: Mamba-3's rotation × the delta cluster, MIMO × delta, per-channel decay × delta, Titans momentum on any additive write — orthogonal knobs that compose into one recurrence that nobody hand-wrote a kernel for.

### What FlexSSM's scope is

The matrix is a scope map. The backbone's **free** set is narrower than "mathematically composable": it is **fuse AND fixed-affine state** — the object $S_t = A_t S_{t-1} + B_t$. That cut runs through some ● cells:

- **In scope (config-only / compositional-fuse):** the ⊇ spine and the ● cells where the state stays fixed-affine — a different IR, or a composition of `{𝕊, 𝔻, ℝot, 𝕃_r}` plus drive-rank / drive-conv via the [phase spine](./chunkwise-form.md).
- **Out of scope:** the ○ cells, and the ● cells that need a *growing* or *nonlinear* state — DeltaFormer's KU-cache (grows; not fixed-state), Titans-deep / LaCT (nonlinear-in-state). These are rejected by the frontend or handled above the kernel as hybrid assembly.

So the defensible scope is: FlexSSM autogens the **fused linear/affine core**; hybridization across heterogeneous mixers is orchestration above the backbone, and growing- or nonlinear-state mixers are out.

## Per-primitive admissibility is not enough

Here is the subtlety the whole composability machinery exists to handle. [Admissibility](./admissibility.md) is checked **per primitive** — but the dangerous conflicts are **cross-primitive**. A pair of pieces can each be individually admissible while their *combination* is silently wrong.

The ✗ cells are exactly this. MesaNet × Mamba-3 and MesaNet × RWKV-7 are both individually fine — rotation is the $\mathbb{R}\text{ot}$ generator, the ridge readout is the iterative solver — so a naive frontend would accept the combination and emit a kernel that runs conjugate gradients on an indefinite Gram and returns garbage. This is the precise silent-wrong class the frontend exists to prevent, so FlexSSM encodes the cross-primitive constraint directly.

## Worked example: the PSD-carry conflict

MesaNet's exact readout is a ridge solve over the running key Gram:

$$
o_t = \big((h_{kk} + \lambda I)^{-1} q_t\big)^\top h_{kv},
$$

where $h_{kk}$ is the key-Gram state accumulated *under* the transition's carry. That inverse is only well-posed when the carry keeps $h_{kk} + \lambda I$ symmetric positive-definite. Two generators that are admissible on their own destroy that property.

::: theorem PSD-carry constraint (`psd_carry_conflict`)
A ridge (MesaNet) readout composes with a transition carry **only if** the carry preserves the positive-definiteness of the running key Gram $h_{kk} + \lambda I$. The following admissible carries break it, so the otherwise-valid pieces do not compose:

- **rotation** — a complex / unit-modulus carry takes the Gram out of the real-symmetric-PSD class the ridge solve assumes (MesaNet × Mamba-3);
- **additive low-rank (delta) correction** — it perturbs the carry so the running state is no longer the key Gram, and its erase half can drive $h_{kk}$ indefinite; the Gram-inverse readout is the *alternative* to the delta rule, not a composition with it (MesaNet × RWKV-7 / negative eigenvalues).

The clean MesaNet (scalar / diagonal decay only) is unaffected.
:::

This is the code-form of those ✗ cells. The check lives in `recurrence_ir.py`:

```python
def psd_carry_conflict(transition):
    if transition.rotation is not None:
        return ("rotation carry — a complex/rotational transition takes the key Gram "
                "out of the real-symmetric-PSD class the ridge solve requires (MesaNet × Mamba-3)")
    if transition.lowrank is not None:
        return ("additive low-rank (delta) correction — it perturbs the carry so the running "
                "state is no longer the key Gram and can become indefinite (MesaNet × RWKV-7)")
    return None
```

Both front doors enforce it. `Recurrence._check` (the declarative door) raises a `RecurrenceError` when a `RIDGE` readout meets a conflicting carry; the traced door pre-empts the same conflict with a `TraceError`. The verdict points at the conflict and the theory anchor instead of compiling a wrong kernel — it would otherwise run the solve on an indefinite matrix and return numbers that are subtly, silently wrong.

The general form is a future direction: let a solver/readout *declare* its requirement (e.g. `requires_psd_carry`) and have the IR validator check it against the transition, rather than a hand-written predicate per solver. `psd_carry_conflict` is that requirement in code form for the one iterative solver in the current version.

::: aside The negative-eigenvalue echo
The same constraint shows up from the literature side: the state-tracking knob that lets a gate range over $[0, 2]$ / $(-1, 1)$ composes into GDN, RWKV-7, and GDN-2, but **does not compose with MesaNet** — it breaks the positive-definiteness of $h_{kk} + \lambda I$ and the CG solve. Same wall, reached two different ways.
:::

## Where performance concentrates

A consequence of all this composing: performance does **not** spread across variants — it pools into a tiny shared core. Essentially every in-scope variant routes through three primitives: the score MMA, the state-update MMA, and the [triangular inverse](./chunkwise-form.md) (with the CG solver layered on the state-update GEMM). Get those three right, plus the two known cliffs — the per-channel-decay backward fold and the fp32-solve / bf16-matmul dtype policy — and the entire ⊇-and-● upper triangle inherits the performance.

## Next steps

- **[Admissibility](./admissibility.md)** — the per-primitive gate, and why admission implies correctness.
- **[The Chunkwise Form](./chunkwise-form.md)** — the shared substrate the composing primitives plug into.
- **[The Faithfulness Gate](../authoring/faithfulness-gate.md)** — the numerical check behind the structural rejections.
- **[The Variant Zoo](../variants/zoo.md)** — the reachable points in the composition space.
