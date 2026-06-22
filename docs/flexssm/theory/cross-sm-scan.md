---
title: Sequence-Parallel Prefill via a Two-Level Affine-Monoid Scan
description: The occupancy fix for long-context single-sequence prefill — a two-level hierarchical scan over the affine transition monoid, PyTorch-validated at machine precision, and the constructive proof that any transition admits a parallel chunkwise form.
---

# {{ $frontmatter.title }}

::: aside Advanced / research-level
This page is a kernel/theory design note: it explains how FlexSSM keeps the GPU busy when prefilling a *single* long sequence, and proves along the way that *every* admissible recurrence has a parallel chunkwise form. It is research-level and assumes the occupancy story of the [SM100 kernel](../kernel/sm100.md). If you only want to know *which* recurrences are admissible, read [Admissibility](../concepts/admissibility.md) instead.
:::

This is a design sketch, **PyTorch-validated** in `tests/scan_proto.py`. It does double duty: it is the highest-leverage performance fix for long-context prefill, **and** it is the concrete construction proving that the chunk-boundary recurrence is a parallel monoid scan for *any* transition — so a parallel chunkwise form always exists.

## The problem: occupancy, not bandwidth

The serial chunk loop runs over $N$ chunks inside one CTA per $(\text{batch},\,\text{head})$. The grid is therefore **independent of sequence length $L$**. A single long sequence ($B=1$) launches only $B\cdot H$ CTAs — a few dozen — onto $\sim148$ SMs, leaving **70–98% of the machine idle**. The [SM100 kernel](../kernel/sm100.md) roofline confirms prefill is memory-/occupancy-bound, not compute- or pure-bandwidth-bound; the binding resource at low batch is **SM occupancy**. The fix is to manufacture parallel work along $L$.

## The solution: split the sequence, scan the boundaries

The cross-chunk recurrence $S_{\text{chunk}} = T_c\, S_{\text{chunk}-1} + \text{drive}_c$ composes under an **associative** affine product. Writing a chunk summary as the pair $(T, b)$ — its net transition and its accumulated drive —

::: proposition The affine monoid
$$(T, b) \circ (T', b') = (T'T,\ T'b + b')$$
is associative, with identity $(I, 0)$. The chunk-boundary recurrence is a scan over this monoid.
:::

Associativity is exactly what makes the boundary recurrence a **parallel scan** (Blelloch). It parallelizes as a two-level scan:

- **Level 0 (local, parallel).** Split the sequence into $G$ segments; each CTA runs the ordinary serial chunkwise pass *within* its segment, emitting a from-zero partial output $O_{\text{partial}}$ and a per-segment summary $(\hat A_g, S_{\text{loc}})$ — the segment's net transition and accumulated state.
- **Level 1 (boundary scan).** A cheap parallel scan across the $G$ segment summaries produces each segment's *entering* state.
- **Correction (parallel).** Each CTA adds the inter-segment contribution of its entering state through the query side.

This turns $B\cdot H$ CTAs into $B\cdot H\cdot G$ — enough to fill the SMs.

## Realization: FlashAttention-style split + combine

Use the **kernel boundary as a free, robust grid barrier** — the FlashAttention split-KV pattern (`is_split_kv`, `out_partial`). The main kernel stays the single source of truth: a `const_expr Split` branch makes it write partials and summaries, and a small combine kernel does the cross-segment boundary scan plus the query-side correction. The I/O contract:

```text
O_partial   from-zero output of each segment
qeff        effective query (statemap · cumA) that folds the within-segment
            decay into one family-agnostic combine GEMM
Âhat + S_loc per-segment transition + state summaries
```

For the **delta family** the per-segment summary $\hat A_g$ is a $[D_k, D_k]$ operator (materialized, or WY-factored); the boundary scan applies it via GEMM. So the *same* machinery covers diagonal and DPLR — the two-level scan is family-agnostic, exactly as the [shared chunkwise backbone](../concepts/admissibility.md) promises: split the sequence once, and every generator family rides the same split/combine contract.

## The constructive result: any $A_t$ has a parallel chunkwise form

The occupancy fix is also a theorem. The chunk-boundary recurrence is a scan over the affine monoid $(T,b)$ **for any transition $A_t$ whatsoever** — the product is associative regardless of what the $T$ are. So:

::: corollary Universality of the parallel chunkwise form
For every transition ensemble, the cross-chunk recurrence parallelizes as a two-level affine-monoid scan. A parallel chunkwise form therefore always *exists*.
:::

This is the existence half of the story the [Characterization Theorem](./characterization.md) opens with: a parallel form always exists; the dichotomy lives entirely in its *cost* (the carry width $m$, the work $W$, matmul-richness). What changes across families is only how expensive the segment summary $\hat A_g$ is to carry and apply — $O(d)$ for the abelian families, a $[D_k,D_k]$ operator for delta — not whether the scan is possible.

## Validation

`tests/scan_proto.py` reproduces the serial chunkwise forward at **$\sim 10^{-15}$** for both the diagonal and the full-DPLR family, for every segment count $G \in \{1, 2, 4, 8\}$. The math and the split/combine I/O contract are confirmed before any CUDA — the same source-first discipline the [reference backend](../getting-started/quickstart.md) uses everywhere.

## When it pays

HBM cost is **$\sim 1.3$–$1.5\times$ serial** (the query is read twice; $k, v$ once). It is worth it only in the **tile-starved** regime $B\cdot H \lesssim 148$; once the batch already saturates the SMs, the plain serial form wins. The crossover is at $B\cdot H \approx 148$. Numerically it is *more* stable than a global cumulative product: segments are bounded by decay, so they never overflow or underflow.

## See also

- [The SM100 Kernel](../kernel/sm100.md) — the Blackwell occupancy story this scan is built to fix.
- [The Characterization Theorem](./characterization.md) — why existence of a parallel form is universal but its *cost* is what the theory actually characterizes.
