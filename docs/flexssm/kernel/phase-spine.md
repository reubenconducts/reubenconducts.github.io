---
title: The Phase Spine
description: One kernel class, one universal phase spine, the fixed per-chunk GEMM chain, and the const_expr specialization that bakes only the live branches of each variant.
---

# {{ $frontmatter.title }}

There is exactly **one** chunkwise prefill kernel in FlexSSM: a single CuTe-DSL class, `FlexSSMPrefillForwardSm100`. Every supported Blackwell variant — GLA, RetNet, Mamba-2/SSD, DeltaNet, GDN, KDA, RWKV-7 — runs *this* class. They differ not by being different kernels but by being different **specializations** of the same one, and the structure that lets a single body absorb all of them is the **universal phase spine**.

This is the heart of the chunkwise kernel backbone. The [chunkwise form](../concepts/chunkwise-form.md) tells you that every admissible recurrence factors into the same five computational stages; the phase spine is that factorization realized in hardware, and `cutlass.const_expr` is what lets one kernel carry all of it without paying for the branches a given variant doesn't use.

## One spine, five phases

Read any chunkwise linear-attention kernel — Mamba-2's SSD, FlashInfer's Gated DeltaNet, Kimi's KDA — and the same skeleton appears. FlexSSM names it once and makes every variant run it:

```text
PREP  →  SCORE  →  SOLVE (opt)  →  STATE  →  OUTPUT
```

| Phase | Name | What it computes |
|---|---|---|
| 0 | **PREP** | feature map; decay log-cumsum (and phase cumsum → RoPE); operand pre-scaling; q-scale |
| 1 | **SCORE** | the intra-chunk matrices — $A_{qk}=\mathrm{tril}(QK^\top)$ always; $W_{kk}$, $W_{qb}$, $W_{ab}$ when the transition is low-rank — decay-masked |
| 2 | **SOLVE** | the chunk-local triangular inverse $A_{\mathrm{inv}} = (I + \mathrm{tril}(\beta KK^\top))^{-1}$ and the pseudo-values it produces — **present only for the delta family** |
| 3 | **STATE** | the cross-chunk recurrence $S \leftarrow \mathrm{decay}\cdot S + K^\top(\text{new }V)$ |
| 4 | **OUTPUT** | $O = O_{\text{intra}} + Q\cdot S$; output transform; TMA store |

The spine maps cleanly onto the math. Recall the [affine-in-state IR](../concepts/recurrence-model.md): $S_t = A_t S_{t-1} + B_t$, $o_t = C_t S_t$. Lifting that recurrence to operate on a whole chunk at once produces exactly these stages — score the within-chunk interactions ($QK^\top$), *solve* the within-chunk triangular system that the low-rank correction induces, carry the state across the chunk boundary, then read out. The naive sequential recurrence and the chunkwise spine compute the same function; the spine just batches the work into matmul-rich phases a tensor core can saturate.

::: aside Why "spine"
The five phases are not a menu the author picks from. They are the fixed dependency chain every chunkwise-admissible variant traverses — score before you can solve, solve before you can update the state, update the state before you can read out the next chunk. A variant chooses *what fills each phase*, never the order.
:::

## The fixed per-chunk GEMM chain

The spine's concrete realization on Blackwell is a fixed chain of UMMA (tcgen05) matmuls that one warp issues, in dependency order, for every chunk. The chain is written **once** as a *union* — the superset of GEMMs any variant could need — and each variant-specific link is guarded by `cutlass.const_expr`. The kernel's own docstring (`prefill_forward.py`) states it for tokens $[cC, (c{+}1)C)$ of chunk $c$:

```text
GEMM 1  kk       W_kk     = K @ Kᵀ          delta only   (SCORE)
GEMM 2  qk       W_qk     = Q @ Kᵀ          always       (SCORE)
GEMM 3  k*state  KS       = K @ S_prev      delta only   (SCORE)
GEMM 4  q*state  QS       = Q @ S_prev      always       (SCORE/STATE bridge)
GEMM 5  new_v    NV       = A_inv @ (V−KS)  delta only   (SOLVE)
GEMM 6  qkv      O_intra  = W_qkv @ NV      always       (SCORE/OUTPUT)
GEMM 7  kv_upd   dS       = Kᵀ @ NV         always       (STATE)
Epilogue:  O = O_intra + QS ;  S_next = decay·S_prev + dS
```

The diagonal family's chain is a **strict subset** of the delta family's. When `cfg.solve_is_triangular` is `False`, GEMMs 1 (`kk`), 3 (`k*state`), and 5 (`new_v`) are guarded out — they are *exactly* the SOLVE work and the score work that feeds it. So the 4-GEMM diagonal kernel and the 7-GEMM GDN kernel are not two programs: they are the same chain with three links compiled off. In the source, each delta-only GEMM sits behind `if const_expr(self.solve_is_triangular):`, and the issue body is otherwise shared verbatim.

A few details that make the chain real rather than schematic, all verified against `gemms.py` and the operand setup in `prefill_forward.__call__`:

- **The accumulators are multiplexed in TMEM.** For the delta family, GEMMs 1/2/3/5 all write the *same* 2-stage `shared_acc` region (shape $[D_v, B_t]$) — `kk`, `qk`, `k*state`, and `new_v` cycle through it under producer/consumer handshakes. GEMM 6 (`qkv`) accumulates **on top of** the scaled $Q\cdot S$ already sitting in the `q_state` accumulator (`mma.set(ACCUMULATE, run_q_state or ...)`), which is how $O = O_{\text{intra}} + QS$ falls out of a single accumulator rather than a later add.
- **Operand majors differ per GEMM.** `qk` reads both operands from SMEM ($K$-major); `qs` and `qkv` read their A-operand from TMEM (the carried $S^\top$ / V-carry); `kv` reads its A from TMEM and B as MN-major. The diagonal family swaps in `qkv_ss` / `kv_ss` atoms whose A-operand is raw $V$ read straight from SMEM (no TMEM V-carry bridge), since with no SOLVE there is no pseudo-value to stage.
- **Issue order is load-bearing.** Buffer releases are `tcgen05.commit`-ordered, and the dual-CG_INTRA `shared_acc` soundness waiver leans on GEMM 6 preceding GEMM 7. The order in the chain is not cosmetic; it is the dependency contract the pipeline protocol is proven sound against (see [The Derivation Stack](./derivation-stack.md)).

## SOLVE is the only optional phase

Phases 0, 1, 3, and 4 run for every variant. **Phase 2 (SOLVE) is the single phase that appears or disappears**, and it is what splits the zoo into two families:

- **Diagonal family** (`solve_kind = none`) — GLA, RetNet, Mamba-2/SSD. The transition is purely diagonal, so the within-chunk system is the identity. There is nothing to invert: the intra-chunk mixing is a one-shot decay mask $\exp(\text{segsum})$ applied elementwise, and SOLVE compiles out entirely (GEMMs 1/3/5 vanish).
- **Delta family** (`solve_kind = triangular`) — DeltaNet, GDN, KDA, RWKV-7. The rank-1 additive correction $-\beta k k^\top$ couples tokens within the chunk, producing a unit-lower-triangular system that must be inverted to recover the pseudo-values. SOLVE is present.

This is the reframing the backbone is built on: the inverse is **not a fork between two kernel families** — it is one optional phase inside one kernel. In source, the entire phase sits behind a compile-time predicate:

```python
if const_expr(cfg.has_chunk_solve):   # solve_kind is not SolveKind.NONE
    ...                                # Phase-2 SOLVE body
```

`has_chunk_solve` is a pure-Python property on the [spec](../architecture/the-spec.md). When it is `False`, the branch and everything downstream of it (the `W_kk` score GEMM, the inverse, the pseudo-value GEMM) are *not in the compiled kernel at all* — not skipped at runtime, but absent from the SASS.

## Each phase, concretely

The five phases are warp programs that run concurrently and hand chunks off through `mbarrier` pipelines. Mapping each to its source operators:

::: definition PREP (Phase 0)
The gate / decay log-cumsum and operand prescaling. For a **scalar** gate the gate warp does an `ldg`, takes `log2`, and runs a warp-shuffle prefix sum to produce `sCumsumlog`, `sCumprod`, and `sDrive = exp2(cs_last − cs)` — the decay attaches *post-GEMM* as an epilogue scale (it commutes through the contraction). For a **per-channel** gate the gate warp only `cp.async`s the raw $[B_t, D_k]$ log-decay tile; CG_INTRA then cumsums it per channel ($cs_t = \log_2 e \cdot \sum_{\ell \le t} g_\ell$) and writes the *prescaled* operands $sQmul = q\,e^{+cs}$, $sKdiv = k\,e^{-cs}$, $sKmul = k\,e^{+cs}$, $sKdrive = k\,e^{cs_{\text{last}}-cs}$ — the decay must ride the operands because a per-channel factor does not commute through the $D_k$ contraction. Rotation (RoPE) is the same shape: cumsum the per-step angles to a global $\Theta$, then rotate $q,k$ by $R(-\Theta)$ into the same prescaled buffers.
:::

::: definition SCORE (Phase 1)
The intra-chunk masked scores, built by `ScoreBuild.TCGEN05` (the shared tcgen05/UMMA path). GEMM 2 produces $A_{qk}=QK^\top$ into the score accumulator; CG_INTRA's `score_epilogue` reads it back from TMEM, multiplies by the pairwise decay factor $T[i,j]=e^{cs_i-cs_j}$ (scalar gate) and the head scale, applies the strict causal mask ($v$ if $i \ge j$ else $0$, giving $\mathrm{tril}$), and stores the masked $W_{qk}$ to the `sQk` SMEM buffer that GEMM 6 will consume. For the delta family it also runs GEMM 1 ($W_{kk}=KK^\top$) and a `kk` epilogue that bakes $W_{kk}[i,j] \mathrel{*}= T[i,j]\,\beta_i$ into `sAinv`, the matrix SOLVE will invert.
:::

::: definition SOLVE (Phase 2, delta only)
Build $I + M_{kk}$ from the masked $\beta KK^\top$, invert the unit-lower-triangular system on-device to get $A_{\mathrm{inv}}=(I+M_{kk})^{-1}$, and form the pseudo-values $NV=(I+M_{kk})^{-1}(V-KS)$ via GEMMs 3 and 5. CG_INTRA runs the inverse in-place on an fp16 SMEM buffer; the per-column $\beta_j$ scaling is folded in after the last stage ($A_{\mathrm{inv}}[i,j]\mathrel{*}=\beta_j$). The diagonal family's `const_expr` guard removes this entire phase — the most expensive optional work in the kernel. Its hierarchical structure is detailed in [SM100 / Blackwell](./sm100.md).
:::

::: definition STATE (Phase 3)
The cross-chunk recurrence. GEMM 7 (`kv_update`) contracts $K^\top$ against the (pseudo-)values to produce $dS$, the chunk's contribution to the state. For the **delta family** this accumulates directly onto $\Phi\cdot S_{\text{prev}}$ in a TMEM-resident state region (read-modify-write), with the decay $\Phi$ applied to $S_{\text{prev}}$ first; the state never leaves the SM. For the **diagonal family** GEMM 7 writes a *fresh* $dS$ each chunk and the recurrence $S \leftarrow \mathrm{sdec}\cdot S + dS$ runs in CG_INTER's registers (no TMEM state). Note the inter-chunk term that feeds OUTPUT is $(q \cdot \text{read})\,S$ — GEMM 4 ($Q\cdot S_{\text{prev}}$) — scaled by $e^{+cs}$.
:::

::: definition OUTPUT (Phase 4)
The readout and store. The intra-chunk contribution $O_{\text{intra}}=W_{qkv}\cdot NV$ (GEMM 6) accumulates on top of the scaled $Q\cdot S_{\text{prev}}$ already in the `q_state` accumulator, giving $O = O_{\text{intra}} + QS$ in one region. CG_INTER converts the fp32 accumulator to the IO dtype, R2S-copies it (transposed) into the `sO` staging buffer, and the epilogue warp TMA-stores it to global memory.
:::

## `const_expr` bakes only the live branches

`FlexSSMPrefillForwardSm100` is written as the **union** of every variant's behavior, with each variant-specific stretch guarded by `cutlass.const_expr` keyed on a spec field (`solve_is_triangular`, `gate_is_per_channel`, `has_kdrive`, `has_conv_tap`, `has_rotation`, …). The guards are resolved at trace time, before any code is generated, so each `cute.compile` of the class produces a concrete kernel containing **only the branches that variant turns on**. An absent phase vanishes; an absent operand stream costs zero instructions; an unimplemented fork fails at trace time with the variant and the missing branch named (the constructor calls `cfg.implementability()` and raises `NotImplementedError`), never as a silent wrong answer or a GPU fault.

::: theorem The specialization principle
Anything that differs between two variants is either a [spec](../architecture/the-spec.md) field, a value a [planner derives](./derivation-stack.md) from one, or a `const_expr` fork in device code keyed on one. A literal in kernel code that would have to change if the variant changed is a bug. This is what makes "one kernel" true rather than aspirational: the body has no per-variant code paths that aren't reducible to a compile-time predicate.
:::

## Phases become warp roles, in two compute groups

The spine is a *dependency* structure; on Blackwell it is realized as **warp specialization**. Rather than every thread marching through all five phases, the phases are assigned to dedicated warp roles that run concurrently and hand off through `mbarrier` pipelines. The two heavy roles are the **compute groups**:

- **CG_INTRA (warps 0–3)** — the SCORE and SOLVE side. It runs the per-channel decay cumsum, builds the decay-masked scores (the `qk` and `kk` epilogues), runs the on-device triangular inverse, and writes the prescaled GEMM operands. It is the producer of `sQk`, `sAinv`, and the prescaled `sQmul/sKdiv/sKmul/sKdrive`.
- **CG_INTER (warps 4–7)** — the STATE and OUTPUT side. It carries the per-family state recurrence (TMEM read-modify-write for delta, register-resident for diagonal), forms the pseudo-value deltas $V-KS$, scales the $Q\cdot S$ accumulator, and drives the output epilogue into `sO`.

The remaining four warps are thin auxiliaries:

- the **mma** warp (warp 8) issues the entire UMMA GEMM chain above — it is the single GEMM issuer the whole kernel funnels through;
- the **tma** / load warp (warp 9) streams $Q/K/V$ via TMA;
- the **gate** warp (warp 10) loads the decay / $\beta$ / angle factors;
- the **epi** warp (warp 11) TMA-stores the result.

So the same spine that organizes the math also organizes the silicon: each phase is a producer or consumer in a dataflow graph, CG_INTRA feeds the MMA warp, the MMA warp feeds CG_INTER, and the warps stream chunks through it. How that graph is derived — and the soundness law that keeps the pipeline correct — is the subject of [The Derivation Stack](./derivation-stack.md). How the roles map onto Blackwell's tensor cores, TMEM, and the pool-exact register split is [SM100 / Blackwell](./sm100.md).

## Where to go next

- **[The Chunkwise Form](../concepts/chunkwise-form.md)** — why every admissible recurrence factors into these five phases.
- **[The Spec](../architecture/the-spec.md)** — the `SSMKernelSpec` fields the `const_expr` guards read.
- **[The Derivation Stack](./derivation-stack.md)** — how the dataflow graph and resource plans are derived per config.
- **[SM100 / Blackwell](./sm100.md)** — the tcgen05/TMEM realization of the spine, the 12-warp roster, and the triangular inverse.
