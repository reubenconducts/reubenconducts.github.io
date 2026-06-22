---
title: The Variant Zoo
description: Every supported FlexSSM variant — its generator recipe, family, and live kernel status.
---

# {{ $frontmatter.title }}

The variants below look different on paper, but they all ride the **same chunkwise kernel backbone** — one `FlexSSMPrefillForwardSm100` that specializes on a composed `SSMKernelSpec` through `const_expr`. Authoring a new entry is a few lines of math on a state; the backbone supplies the performant kernel. This page is the live status table: what each preset *is*, which **family** of carry it belongs to, and whether a device body ships for it today.

::: aside How the families map to the carry
Each variant's transition $A_t$ is built from a small, closed set of **generators** — scalar ($\mathbb{S}$), diagonal ($\mathbb{D}$), rotation ($\mathbb{R}\mathrm{ot}$), and additive low-rank / delta ($\mathbb{L}$). The family is just which generators the carry uses. See [The Recurrence Model](../concepts/recurrence-model.md) for the algebra.
:::

## Reading the status column

Every preset in `flexssm/kernels/presets.py` is **authored** (it has a recurrence in `engine.checks.the_zoo()`) and **lowers** to a concrete `SSMKernelSpec` — that much is true for all 19. Status splits them further:

- **🟢 Green** — validated end-to-end *and* a device body runs it on Blackwell (SM100). These pass `SSMKernelSpec.implementability()` *and* have a shipped dataflow plan.
- **🟡 Stubbed** — interface-complete: it authors, classifies, lowers to a spec, and runs on the PyTorch reference, but the SM100 kernel has no body yet. Either `implementability()` returns `False` (no matching device body) or the dataflow plan is still pending. The kernel constructor raises `NotImplementedError` *by name* rather than failing silently.

The stub wall is the second of FlexSSM's two rejection walls — admissible math that the current kernel build can't yet serve. (The first wall, non-affine math that has *no* chunkwise form at all, is rejected earlier by the theory; nothing inadmissible reaches this table.)

## Diagonal family

Magnitude-only carry — the transition is $A_t = a_t I$ (scalar $\mathbb{S}$) or $A_t = \mathrm{diag}(a_t)$ (diagonal $\mathbb{D}$). No chunk solve (`solve_kind = NONE`): the cross-chunk combine is a pure GEMM, and the per-token decays fold into a cumulative-sum prescale. This is the [linear-attention substrate](../concepts/recurrence-model.md) at its simplest.

| Variant | Generator recipe | Carry | Status |
|---|---|---|---|
| `linear_attn` | no carry + kv drive + linear readout | none | 🟢 Green |
| `retnet` | scalar ($\mathbb{S}$) decay + kv drive + linear readout | $\mathbb{S}$ | 🟢 Green |
| `mamba2_ssd` | scalar ($\mathbb{S}$) decay at the wide tile (chunk 128, $d_k$ 64) + kv drive | $\mathbb{S}$ | 🟢 Green |
| `gla` | diagonal ($\mathbb{D}$, per-channel) gate + kv drive + linear readout | $\mathbb{D}$ | 🟢 Green |
| `based` | diagonal ($\mathbb{D}$) gate + `elu+1` feature map | $\mathbb{D}$ | 🟡 Stubbed — diagonal-family bodies need `feature_map = identity`; the `elu+1` host pre-map is pending |

## Delta family

A diagonal/scalar carry composed with an **additive low-rank (delta) correction** $\mathbb{L}$ — the rank-1 erase $S(I - \beta_t \hat k_t \hat k_t^\top)$ that subtracts what memory already holds at the key. This induces a per-chunk **triangular** solve (`solve_kind = TRIANGULAR`), the UT-transform inverse. The shipped bodies are rank-1 only and require a scalar or diagonal gate.

| Variant | Generator recipe | Carry | Status |
|---|---|---|---|
| `gated_deltanet` | scalar ($\mathbb{S}$) gate + rank-1 delta ($\mathbb{L}$) + L2-norm keys | $\mathbb{S}\!\circ\!\mathbb{L}$ | 🟢 Green |
| `gdn` | scalar ($\mathbb{S}$) gate + rank-1 delta + L2-norm keys, scheduled for the FlashInfer varlen/GQA problem | $\mathbb{S}\!\circ\!\mathbb{L}$ | 🟢 Green — bit-for-bit vs. the vendor kernel |
| `kda` | diagonal ($\mathbb{D}$) gate + rank-1 delta + L2-norm keys | $\mathbb{D}\!\circ\!\mathbb{L}$ | 🟢 Green — bit-for-bit vs. the vendor kernel |
| `rwkv7` | diagonal ($\mathbb{D}$) gate + rank-1 delta correction (DPLR) | $\mathbb{D}\!\circ\!\mathbb{L}$ | 🟢 Green |
| `deltanet` | rank-1 delta ($\mathbb{L}$) + L2-norm keys, **no decay** | $\mathbb{L}$ | 🟡 Stubbed — admissible, but the kernel only ships delta bodies for the *gated* families (`gate_kind = none` has no body) |
| `rank2_delta` | diagonal ($\mathbb{D}$) gate + **rank-2** delta (DeltaProduct / multi-stream DPLR) | $\mathbb{D}\!\circ\!\mathbb{L}^2$ | 🟡 Stubbed — rank-1 delta bodies only; the joint $C\cdot r$ solve is over the default TMEM budget |

::: example The smallest possible change
`gated_deltanet`, `gdn`, and `kda` are the *same* delta math; only the gate generator and the schedule differ. KDA is GDN with one line swapped — `scalar(g)` → `decay(g)` (per-channel). Same kernel, one generator changed. The [Cookbook](./cookbook.md) walks the diff.
:::

## Complex family

A magnitude carry composed with the **rotation generator** $\mathbb{R}\mathrm{ot}$ — a data-dependent RoPE applied as a frame change on $q$ and $k$. Rotation is an orthogonal knob (`rotation = True`) from the magnitude gate, so pure rotation, decay alone, or both compose freely. Because per-complex-channel magnitude and rotation **commute**, products still combine by a cumulative sum (the Baker–Campbell–Hausdorff first term) — an $O(d)$ carry, a scan rather than a GEMM.

| Variant | Generator recipe | Carry | Status |
|---|---|---|---|
| `rotation` | pure rotation ($\mathbb{R}\mathrm{ot}$, RoPE) carry, no magnitude decay | $\mathbb{R}\mathrm{ot}$ | 🟡 Stubbed — dataflow pending the rotation pipes (Phase-0 rotate + `finalize_state`) |
| `complex_ssm` | diagonal ($\mathbb{D}$) magnitude decay + rotation ($\mathbb{R}\mathrm{ot}$) | $\mathbb{D}\!\circ\!\mathbb{R}\mathrm{ot}$ | 🟡 Stubbed — the rotation pipes are not yet shipped |

## Iterative-drive family

Variants whose drive or readout reaches beyond the rank-1 $k v^\top$ substrate — extra MIMO write streams, a trapezoidal 2-tap lookback, or a ridge readout that carries a second Gram state. These are **drive-side / readout-side**: rotation and the magnitude generators above stay untouched. Mamba-3 composes several of them at once.

| Variant | Generator recipe | Drive / readout | Status |
|---|---|---|---|
| `mimo` | rank-2 MIMO drive ($R$ extra $(k,v)$ write streams), no decay | rank-$R$ drive | 🟡 Stubbed — needs the widened state-update GEMM |
| `diag_mimo` | diagonal ($\mathbb{D}$) decay + rank-2 MIMO drive | $\mathbb{D}$ + rank-$R$ drive | 🟡 Stubbed |
| `trap` | trapezoidal 2-tap drive $\gamma_t k_t + \beta_t k_{t-1}$, no decay | 2-tap drive | 🟡 Stubbed — needs the shifted stream + 1-token halo |
| `diag_trap` | diagonal ($\mathbb{D}$) decay + trapezoidal 2-tap drive | $\mathbb{D}$ + 2-tap drive | 🟡 Stubbed |
| `mamba3` | scalar ($\mathbb{S}$) gate + partial dt-scaled rotation ($\mathbb{R}\mathrm{ot}$) + trapezoidal 2-tap drive + optional rank-$R$ MIMO | $\mathbb{S}\!\circ\!\mathbb{R}\mathrm{ot}$ + 2-tap (+ MIMO) | 🟡 Stubbed — fp64-verified at the reference; dataflow pending the rotation pipes |
| `mesanet` | scalar ($\mathbb{S}$) gate + ridge-solve readout (CG against an auxiliary Gram state) | $\mathbb{S}$, ridge readout | 🟡 Stubbed — no kernel bodies for `solve_kind = iterative` |

::: aside Stubbed is not blocked
A stubbed variant already authors, classifies, and runs on the validated PyTorch reference (any device). Mamba-3, for instance, is fully **fp64-verified at the reference** — see the [Cookbook](./cookbook.md). What's missing is only the fused Blackwell body, and the spec it lowers to is exactly what the body will specialize on.
:::

## At a glance

| Family | Green (kernel body ships) | Stubbed (reference-only) |
|---|---|---|
| Diagonal | `linear_attn`, `retnet`, `mamba2_ssd`, `gla` | `based` |
| Delta | `gated_deltanet`, `gdn`, `kda`, `rwkv7` | `deltanet`, `rank2_delta` |
| Complex | — | `rotation`, `complex_ssm` |
| Iterative-drive | — | `mimo`, `diag_mimo`, `trap`, `diag_trap`, `mamba3`, `mesanet` |

## Next steps

- **[The Cookbook](./cookbook.md)** — five runnable walkthroughs (Mamba-2, GDN, KDA, Mamba-3, and a brand-new variant), with the authored recurrences and their validation guarantees.
- **[The Recurrence Model](../concepts/recurrence-model.md)** — the affine-in-state IR and the four generators that build every carry above.
- **[The Faithfulness Gate](../authoring/faithfulness-gate.md)** — how the green entries are kept honest against the chunkwise reference and the vendor kernel.
