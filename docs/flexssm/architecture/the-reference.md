---
title: The Reference Backend
description: The pure-PyTorch ground truth — the phase-hook contract, the four-phase skeleton, the composable primitive library, and the fp64 backward oracle.
---

# {{ $frontmatter.title }}

Every claim FlexSSM makes about a kernel is measured against a pure-PyTorch reference. The reference *is* the chunkwise kernel backbone, written once in plain torch: a fixed four-phase forward that composes small structural add-ons. It runs on any device (CPU included), it is the same code path the [faithfulness gate](../authoring/faithfulness-gate.md) checks the authored math against, and its fp64 form is the oracle the [engine](./the-engine.md#the-oracle-gate--verify) gates the compiled kernel against. This page maps `flexssm/core/` and `flexssm/backward/`.

## The contract — `StructuralPrimitive`

The forward is split into five phases, and a **primitive** is anything that hooks one or more of them. The base class pins the *semantics* of each hook, and every hook defaults to a **no-op**:

```text
Phase 0  load/prep   ->  prep()              cumsum / feature-map; write factors to ctx
Phase 1  score       ->  contribute_intra()  build the intra-chunk score matrices
Phase 2  solve       ->  solve_spec() / contribute_solve()   chunk-local solver (OPTIONAL)
Phase 3  state       ->  state_update()      additive ΔS for the chunk; carry via decay
Phase 4  output      ->  readout()           additive o-term for the chunk
```

`StructuralPrimitive` is deliberately **not** an ABC — it has no abstract methods. Every hook is an overridable no-op, so a bare `StructuralPrimitive()` is the inert identity add-on, and a real primitive overrides only the hooks its structure touches. That is what lets primitives *compose*: the skeleton calls every hook on every primitive in phase order, and a primitive that does not care about a phase simply does nothing there. Each method maps 1:1 to a phase of the CuTe-DSL kernel, so the reference doubles as the kernel's executable specification.

Beyond the five forward phases the contract carries three more families of hooks. **Frame hooks** (`init_state` / `finalize_state`) transform an incoming state into the working frame and the outgoing state back to the canonical frame — identity for most primitives, used by rotation to enter and leave the RoPE frame. A **metadata hook** `state_rank_delta()` reports how much carried-state coupling rank a primitive adds (MIMO and multi-step delta). And a complete set of **adjoint hooks** — `finalize_state_bwd`, `init_state_bwd`, `readout_bwd`, `state_update_bwd`, `contribute_solve_bwd`, `contribute_intra_bwd`, `prep_bwd` — mirror each forward hook for the composable backward, called in reverse phase order.

::: aside The blackboard
Phases communicate through a `ChunkContext` — a per-chunk shared blackboard mirroring smem/tmem/regs in the kernel. It carries the chunked operands (`q`, `k`, `v` reshaped to `[B,H,N,C,*]`), the `DecayFactors`, the universal `A_qk` score, and a free-form `store` dict where primitives keep their scratch (alpha/beta, the WY matrices, MIMO streams). Primitives *write* their contributions in phase order; later phases *read*. The reverse pass uses the adjoint blackboard `BackwardContext`, which threads the running adjoint state `dS` and accumulates the operand cotangents (`dq`, `dk`, `dv`, `d_cs`) plus the per-primitive `coeff_grads`.
:::

### `DecayFactors` — one cumsum, four scales

The canonical Phase-0 product is `DecayFactors`, written by a decay primitive (or seeded as the all-zero identity by the skeleton). It holds the within-chunk inclusive log-decay cumsum `cs` and the per-step log-decay `gk`, and exposes the substrate's four elementwise scales:

| View | Formula | Role |
|---|---|---|
| `read_scale` | $e^{\mathrm{cs}_i}$ | scales $q$ in the inter-chunk read $o \mathrel{+}= (q\cdot\text{read})S$ |
| `exclusive_scale` | $e^{\mathrm{cs}_i - \mathrm{gk}_i}$ | scales $\alpha$ when forming the WY key-side coefficient $w$ |
| `drive_scale` | $e^{\mathrm{cs}_{\text{last}} - \mathrm{cs}_i}$ | scales $k,\beta$ in the state write $\Delta S \mathrel{+}= (k\cdot\text{drive})^\top v$ |
| `state_decay` | $e^{\mathrm{cs}_{\text{last}}}$ | multiplies the carried state $S \leftarrow \text{sdec}\cdot S + \Delta S$ |

`DecayFactors` also carries an `is_identity` flag (true only for the skeleton's all-zero seed). A decay primitive checks that flag to decide *replace vs compose* — composing onto an existing non-seed decay rather than clobbering it — which is what lets a complex-SSM stack a diagonal gate under a rotation. The flag exists to avoid a per-forward host sync (the old `gk.abs().sum() == 0` test forced one). The pairwise log-decay $\mathrm{cs}_i - \mathrm{cs}_j$ (and its strict shift $\mathrm{cs}_i - \mathrm{gk}_i - \mathrm{cs}_j$ for the $\alpha$ rows) is built by `pairwise_logdecay(strict)` and fed to `masked_score`, the shared causal-score helper that computes $A[i,j] = \sum_c \text{left}[i,c]\,\text{right}[j,c]\,e^{\mathrm{logdecay}[i,j,c]}$ with the (strict or inclusive) lower-triangular mask applied.

### `SolveSpec` — the nesting of solvers

The Phase-2 declaration is a three-value enum, and the values nest: `NONE ⊂ TRIANGULAR ⊂ ITERATIVE`. `NONE` means no within-chunk coupling beyond the diagonal mask; `TRIANGULAR` is the closed-form WY / UT-transform $T = (I-L)^{-1}$ the low-rank/delta family needs; `ITERATIVE` is the conjugate-gradient / ridge frontier (MesaNet, TTT) — declared but not in the core composable set.

## The skeleton — `ChunkwiseSSMSkeleton`

A variant is just `ChunkwiseSSMSkeleton(primitives, chunk_size, scale)`. The skeleton owns the **irreducible core every variant shares** — the universal $q\!\cdot\!k^\top\!\cdot\!v$ substrate — and runs the primitive hooks in phase order. Two derived facts are read straight off the primitive list:

```python
def solve_kind(self):  # first non-NONE solve any primitive induces
    for p in self.primitives:
        if p.solve_spec() is not SolveSpec.NONE:
            return p.solve_spec()
    return SolveSpec.NONE

def state_rank(self):  # the base rank-1 carry, plus every primitive's delta
    return 1 + sum(p.state_rank_delta() for p in self.primitives)
```

`state_rank()` is the independent third copy of the number that [`engine.lower` asserts against](./the-spec.md#state-rank-has-one-home) — if the math axis and the reference disagree on coupling rank, lowering fails.

`forward` is `_setup` (Phases 0–2, factored out so the backward can replay it) followed by `_chunk_loop` (Phases 3–4). The **universal substrate** is not a primitive; it is the skeleton's built-in body:

- **Phase 1 — score.** The universal causal score $A_{qk}[i,j] = \sum_c q_i[c]\,k_j[c]\,e^{\mathrm{cs}_i[c]-\mathrm{cs}_j[c]}$ for $j \le i$, built by `masked_score(ctx.q, ctx.k, ...)`.
- **Phase 4 — output.** $o = A_{qk}\,v$ (the intra-chunk local attention, $o_1$) $+\; (q \cdot \text{read})\,S$ (the carried-state read, $o_3$), plus each primitive's additive `readout` term.
- **Phase 3 — state.** $\Delta S = (k \cdot \text{drive})^\top v$ (the universal $kv$ write), plus each primitive's additive `state_update`; then the carry $S \leftarrow \text{state\_decay}\cdot S + \Delta S$.

The chunk loop is sequential over chunks (carrying $S$) but parallel *within* a chunk — exactly the chunkwise form the kernel realizes. Decay primitives supply the factors that scale that substrate; the low-rank primitive is the only one that adds a Phase-2 solve. In the CuTe-DSL kernel these phase blocks map to the warp-specialized phases (load / score / solve / state / out), the primitives map to const-expr-guarded mixins, the blackboard maps to smem/tmem/register handles, and the chunk loop maps to the persistent per-`(batch, head)` tile loop with TMEM-resident state.

## The primitive library — a variant is a list

The composable add-ons (`core/primitives.py`) each supply the factors / extra terms / operand transforms for one piece of structure:

| Primitive | Structure | $A_t$ piece / effect |
|---|---|---|
| `FeatureMap` | $\varphi$ on $q,k$ | premap (Based `elu+1` / L2-norm) in Phase 0 |
| `InputBias` | additive premap bias on $q,k$ | premap (after the feature map, before any trap shift) |
| `ScalarDecay` | one gate shared across channels | $A_t = a_t I$ (a degenerate `DiagonalDecay`) |
| `DiagonalDecay` | per-channel gate | $A_t = \mathrm{diag}(a_t)$; writes the `DecayFactors` blackboard |
| `LowRankDelta` | delta / WY family | $A_t = D_t + \beta_t \alpha_t^\top$; the **only** Phase-2 solve |
| `RotationDecay` | complex-diagonal carry | data-dependent RoPE on $q,k$ — listed **last** |
| `MIMODrive` | rank-$R$ input drive | extra $(k,v)$ streams into the same state; `state_rank_delta = R-1` |
| `TrapezoidalDrive` | 2-tap drive | $\gamma_t k_t + \beta_t k_{t-1}$ |

Compose by listing them: `[DiagonalDecay]` is GLA; `[LowRankDelta]` is DeltaNet; `[DiagonalDecay, LowRankDelta]` is DPLR (KDA / RWKV-7). The frontend's `lower_to_primitives` produces exactly these lists; this is the **reference rail** of [the pipeline](./pipeline.md#the-reference-path-right-rail).

A few details worth pinning down. `DiagonalDecay` does the inclusive within-chunk cumsum in `prep` and folds it into the blackboard; `ScalarDecay` is its subclass that broadcasts a width-1 gate across all $d_k$ channels (and whose gradient therefore sums over $d_k$). `LowRankDelta` is the lone primitive that returns `SolveSpec.TRIANGULAR`: in `contribute_solve` it turns the strictly-lower matrix $A_{ab}$ into the WY transform $T = (I - L)^{-1}$ by forward substitution, then forms the two WY coefficient matrices $u = T(A_{ak}\,v)$ (value side) and $w = T(\text{excl}\cdot\alpha)$ (key side); it carries a **rank-1 fast path** and a **rank-$r$ joint $C\!\cdot\!r$ solve** (the joint solve folds the stream index into the solve dimension, so $A_{ab}$ becomes $Cr\times Cr$). Each `LowRankDelta` instance owns a unique scratch namespace, so a true rank-$r$ correction must be one instance with `rank=r` — two independent rank-1 instances drop the cross-stream coupling unless they are delta-orthogonal within the chunk. `RotationDecay` is listed **last** on purpose: its `prep` rotates not only $q,k$ but every drive stream that an earlier primitive registered, so MIMO and trapezoidal keys are rotated into the RoPE frame; `finalize_state` rotates the accumulated state back to the absolute frame by $+\Theta_L$. `MIMODrive` adds the $R-1$ extra $(k,v)$ streams beyond the skeleton's stream 0; `TrapezoidalDrive` scales the base $k$ by $\gamma$ and adds a one-position-shifted $\beta\cdot k_{t-1}$ stream.

Two reference runners are *not* skeleton primitives. `run_deltaproduct` expands the sequence $n_h\times$ (query only at each group's last micro-step, decay only at the first) and delegates to a `[DiagonalDecay, LowRankDelta]` skeleton, reading the output back at group ends. `mesa_net_chunkwise` is the ridge-readout runner: it carries a *second* state — the Gram matrix $h_{kk} = \sum \text{decay}\cdot(\beta k)k^\top$ alongside $h_{kv}$ — and its per-token readout is the ridge solve $o_t = ((h_{kk} + \mathrm{diag}\,\lambda)^{-1} q_t)^\top h_{kv}$, the `SolveSpec.ITERATIVE` frontier (here done exactly with `torch.linalg.solve`). Both are standalone runners precisely because they break the single-state, additive-drive shape the composable contract assumes.

## The backward — composable adjoint + monolithic oracle

For fixed gates the forward map $(q,k,v,S_0) \to (o, S_T)$ is **linear**, so its gradient is the *adjoint*: a reverse chunk-scan with the transposed transition and GEMM transposes. The backward exists in two independent forms, and they cross-check each other.

**Composable adjoint — `skeleton_bwd.py`.** `ChunkwiseSSMSkeletonBackward` is the structural mirror of the forward skeleton. It first replays the forward (`_setup` + `_chunk_loop` with `record_states=True`) to recover the activations and the per-chunk entering states `S_list`, then runs the reverse in order: `finalize_state_bwd` (the frame adjoint), the reverse chunk loop `n = N-1 … 0` threading the adjoint state `dS`, and finally the batched within-chunk adjoints `contribute_solve_bwd` / `contribute_intra_bwd` / `prep_bwd` and `init_state_bwd → dS0`. Its `_reverse_chunk` owns the reverse of the universal substrate — the $A_{qk}$, $o_1$/$o_3$, $k$-drive, and decay-carry transposes — and calls each primitive's `readout_bwd` / `state_update_bwd` hook at the matching site, accumulating operand cotangents and the decay-factor cotangents (`d_read`, `d_drive`, `d_sdec`) that `prep_bwd` later folds into the gate gradient by reverse-cumsum.

A primitive without a *certified* adjoint cannot be used here. The constructor checks every primitive's `name` against a `_CERTIFIED` set and raises rather than silently returning wrong gradients:

```python
_CERTIFIED = {"scalar_decay", "diagonal_decay", "lowrank_delta",
              "mimo_drive", "trapezoidal_drive", "rotation_decay"}
```

That is the whole forward zoo except the iterative-solve ridge readout (MesaNet) — the diagonal family, the delta/DPLR family at any rank, and the MIMO / trapezoidal / rotation drives.

**Monolithic oracle — `reference.py`.** A separate, per-family explicit forward+backward in fp64: `fwd_diag`/`bwd_diag` (the diagonal family), `fwd_iplr`/`bwd_iplr` (delta, no decay — the UT solve + WY routing), and `fwd_dplr`/`bwd_dplr` (full DPLR: KDA / RWKV-7). The delta family's one non-GEMM step is the WY transform, supplied here as `ut_invert` (forward substitution for $T = (I-L)^{-1}$) and its closed-form adjoint `ut_adjoint`:

$$\bar L = \mathrm{strict\_lower}(T^\top\, \bar T\, T^\top).$$

Each family's explicit backward is validated against autograd-through-the-forward at fp64 — `python -m flexssm.backward.reference` prints `ALL PASS`.

::: theorem Two derivations, one truth
The composable hooks (`skeleton_bwd.py`) and the monolithic per-family backward (`reference.py`) are independent derivations of the same adjoint. The monolithic forms are the cross-check the composable hooks are certified against; `fwd_diag` is also the diagonal forward the kernel's fp64 oracle reuses. Agreement at machine precision (fp64) is the contract.
:::

::: aside The `core ↔ backward` cycle
`LowRankDelta` needs `ut_adjoint` from `flexssm.backward.reference`, and `reference.py` imports from `flexssm.core`. A top-level import would make the module load cyclic. The fix is a **function-local import**: `contribute_solve_bwd` does `from flexssm.backward.reference import ut_adjoint` inside the method body, so the dependency only fires at call time, after both modules have finished loading. The cycle is real at the value level (the closed-form UT adjoint genuinely lives in the oracle file) but broken at the module-load level.
:::

## Its role: the oracle

This backend is the ground truth, in three senses. It is the **definition** (the chunkwise reference *is* what a variant computes), the **oracle** the compiled kernel is validated against (`oracle_check` runs `fwd_diag` / the delta oracle / `fwd_trap` at a small shape on the first compile — see [The Engine](./the-engine.md#the-oracle-gate--verify)), and the **training path** today (the recurrence is differentiable end to end, so you backprop through it while the certified-adjoint kernel replay is still reserved). Because it runs anywhere and is bit-faithful to the naive sequential recurrence, it is the answer to "what *should* the kernel have produced?" at every step.

## Where to go next

- **[The Pipeline](./pipeline.md)** — the reference rail in the full journey.
- **[The Phase Spine](../kernel/phase-spine.md)** — the same four phases, on Blackwell.
- **[The Kernel Spec](./the-spec.md)** — how a primitive list lowers to const-expr knobs.
- **[The Faithfulness Gate](../authoring/faithfulness-gate.md)** — authored math vs this chunkwise reference.
- **[The Chunkwise Form](../concepts/chunkwise-form.md)** — why the four-phase decomposition is the efficient form.
