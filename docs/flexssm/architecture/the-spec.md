---
title: The Kernel Spec
description: SSMKernelSpec = SSMConfig × Schedule × Problem — the three axes a variant factors into, the closed vocabularies they expand to, and the gates that grade them.
---

# {{ $frontmatter.title }}

A variant, on the kernel side, is one frozen value: an `SSMKernelSpec`. It is not hand-written — it is *composed* from three independent axes, each answering a different question. This page is the field reference for that value (`flexssm/kernels/config.py`).

::: definition The three-axis product
$$\textsf{SSMKernelSpec} \;=\; \textsf{SSMConfig} \,\times\, \textsf{Schedule} \,\times\, \textsf{Problem}.$$
- **`SSMConfig`** — the variant's *mathematics*. What a `Recurrence` lowers to; two recurrences with the same `SSMConfig` are the same variant.
- **`Schedule`** — how the kernel *realizes* it: residency, dtypes, register splits. Defaultable from structure; never changes what is computed.
- **`Problem`** — what a call *binds*: shapes and runtime facts, inferred from tensors.

The product is the const-expr knob set the kernel specializes on. The planners consume the composed spec; nothing downstream re-derives the axes.
:::

The spec is **pure Python** — no DSL, no cutlass import. The interface, the presets, and every design check are inspectable off-GPU. The kernel reads `spec.*` under `cutlass.const_expr`, so each `cute.compile` bakes one concrete specialization with no runtime dual-path. This is the FlexSSM thesis in object form: the shared backbone is parameterized once by a flat record of knobs, so authoring a new variant lands a new *value* of this record rather than new kernel code.

## Axis 1 — `SSMConfig` (the mathematics)

The math knobs are the generator algebra made compile-time. Every field is the lowered image of one piece of authored structure (see [The Pipeline](./pipeline.md#1-lower-to-an-ssmconfig)):

| Field | Type | Default | What it carries |
|---|---|---|---|
| `gate_kind` | `GateKind` | `NONE` | magnitude carry: `NONE` / `SCALAR` ($a_t I$) / `DIAGONAL` ($\mathrm{diag}(a_t)$) |
| `rotation` | `bool` | `False` | the $\mathbb{R}\mathrm{ot}$ generator — data-dependent RoPE carry (an *orthogonal* knob to `gate_kind`) |
| `solve_kind` | `SolveKind` | `NONE` | chunk-local solve: `NONE` (diagonal family) / `TRIANGULAR` (delta/DPLR) / `ITERATIVE` (ridge) |
| `lowrank_rank` | `int` | `0` | rank $r$ of the additive low-rank (delta) correction $\sum_r \beta^{(r)}\alpha^{(r)\top}$; `0` = none |
| `mimo_rank` | `int` | `1` | $R$: number of $(k,v)$ drive streams; `1` = the base rank-1 substrate $kv^\top$ |
| `conv_tap` | `bool` | `False` | trapezoidal 2-tap drive $\gamma_t k_t + \beta_t k_{t-1}$ (1-token cross-chunk halo) |
| `feature_map` | `FeatureMap` | `IDENTITY` | $\varphi$ on $q,k$: `IDENTITY` / `ELU_P1` / `L2NORM` |
| `readout` | `ReadoutKind` | `LINEAR` | `LINEAR` ($o_t = q_t^\top S_t$) or `RIDGE` (MesaNet) |
| `output_transform` | `OutputTransform` | `NONE` | epilogue: `NONE` / `ADD_D` / `GATE` / `NORM` |
| `scale` | `float \| None` | `None` | `None` → $d_k^{-1/2}$ |
| `extra_operands` | `tuple[Operand, ...]` | `()` | variant-specific roster rows beyond what the knobs imply |
| `extra_bindings` | `tuple[SiteBinding, ...]` | `()` | variant-specific factor sites beyond what the knobs imply |
| `name` | `str` | `"ssm"` | the variant's label (the spec product defaults to `"linattn"`) |

`gate_kind` and `rotation` are deliberately *separate* knobs: the frontend exposes `rotation_decay` independently of `diagonal_decay`, so pure rotation, decay alone, or both compose freely. A "complex SSM" is simply `gate_kind=DIAGONAL` + `rotation=True`. Likewise `mimo_rank` and `conv_tap` are orthogonal drive knobs (Mamba-3 composes both). The closed generator set behind these knobs is described in [The Recurrence Model](../concepts/recurrence-model.md), and the way they stack into named variants in [Composability](../concepts/composability.md).

### The math enums

The knob types are small closed enums — the generator algebra spelled out:

```python
class GateKind(Enum):     # MAGNITUDE carry only; rotation is a SEPARATE bool, not a GateKind
    NONE     = "none"      # vanilla linear attention
    SCALAR   = "scalar"    # 𝕊  a_t·I       (RetNet / Lightning / Mamba-2 / simple-GLA)  gate width 1
    DIAGONAL = "diagonal"  # 𝔻  diag(a_t)   (GLA / HGRN2 / RWKV6 / KDA)                   gate width Dk

class SolveKind(Enum):    # the frontend names this enum SolverKind (recurrence_ir.py)
    NONE       = "none"        # diagonal family: A_ab = I, Phase 2 compiles out (SSD / GLA)
    TRIANGULAR = "triangular"  # delta / DPLR: UT-transform inverse  (DeltaNet / GDN / KDA / RWKV-7)
    ITERATIVE  = "iterative"   # MesaNet / TTT ridge: chunk-local CG against a Gram state

class FeatureMap(Enum):
    IDENTITY = "identity"
    ELU_P1   = "elu_p1"   # elu(x)+1  (Based-ish)
    L2NORM   = "l2norm"   # x / ‖x‖   (DeltaNet / KDA)

class ReadoutKind(Enum):
    LINEAR = "linear"   # o_t = q_tᵀ S_t                  (the universal substrate readout)
    RIDGE  = "ridge"    # o_t = ((h_kk+λI)⁻¹ q_t)ᵀ h_kv   (MesaNet; aux Gram state; ITERATIVE)

class OutputTransform(Enum):
    NONE  = "none"
    ADD_D = "add_d"   # + D·x skip residual (Mamba-2 SSD)
    GATE  = "gate"    # output gate (SiLU/sigmoid)
    NORM  = "norm"    # GroupNorm / RMSNorm on the output

class ScoreBuild(Enum):
    TCGEN05            = "tcgen05"             # the shared tcgen05 (UMMA) intra-chunk score GEMMs
    SUBCHUNK_MMA_SYNC  = "subchunk_mma_sync"   # KDA's bespoke Ampere mma.sync subchunk build (STUB)

class OperandKind(Enum):
    STREAM = "stream"   # per-token tensor (loaded per chunk; gets a pipe + buffer)
    CONST  = "const"    # per-head learned constant (loaded once per (b,h) tile; no pipe)
    STATE  = "state"    # carried across chunks AND segments (state io rows)
```

::: aside The two names for one enum
The kernel side calls the solve enum `SolveKind`; the frontend IR calls it `SolverKind` (`flexssm/frontend/recurrence_ir.py`). They carry the same three members (`NONE` / `TRIANGULAR` / `ITERATIVE`); `engine.lower` translates one into the other. Likewise note that `rotation` is a *bool*, never a `GateKind` member — magnitude carry and frame rotation are independent generators.
:::

## Axis 2 — `Schedule` (the realization)

The execution knobs. These never change *what* is computed — only how the kernel lays it out on the machine:

```python
@dataclass(frozen=True)
class Schedule:
    chunk_size: int = 64
    io_dtype: str = "bfloat16"; acc_dtype: str = "float32"
    state_dtype: str = "float32"; inverse_dtype: str = "float16"
    score_build: ScoreBuild = ScoreBuild.TCGEN05
    cumsum_on_device: bool = False   # False: host precomputes cumsum(g) (SSD/KDA); True: in-kernel scan (GDN)
    state_in_tmem: bool = False      # False: state in registers (SSD); True: TMEM-resident RMW (GDN/KDA)
    dual_cg_intra: bool = False      # the 16-warp chunk-alternating roster (diagonal-gate only today)
    num_regs_cg_intra: int = 224
    num_regs_cg_inter: int = 256
    num_regs_aux: int = 24
    is_persistent: bool = True
```

| Field | Default | Role |
|---|---|---|
| `chunk_size` | `64` | tokens per chunk (must be a positive multiple of 8) |
| `io_dtype` | `"bfloat16"` | input/output tensor dtype (string; the kernel maps to cutlass types) |
| `acc_dtype` | `"float32"` | accumulator dtype |
| `state_dtype` | `"float32"` | carried-state dtype |
| `inverse_dtype` | `"float16"` | dtype of the triangular-inverse / solve intermediate |
| `score_build` | `TCGEN05` | which intra-chunk score-GEMM path (`TCGEN05` shared, or the KDA `SUBCHUNK_MMA_SYNC` stub) |
| `cumsum_on_device` | `False` | host-precomputed cumsum vs in-kernel scan |
| `state_in_tmem` | `False` | state in registers vs TMEM-resident read-modify-write |
| `dual_cg_intra` | `False` | the 16-warp chunk-alternating CG_INTRA roster (overlaps chunk $c{+}1$'s intra with $c$'s inter) |
| `num_regs_cg_intra` | `224` | register split for the CG_INTRA warp class (must be pool-exact for the roster) |
| `num_regs_cg_inter` | `256` | register split for the CG_INTER warp class |
| `num_regs_aux` | `24` | register split for the auxiliary warp class |
| `is_persistent` | `True` | persistent per-$(b,h)$ tile loop |

The safe default per structure comes from `default_schedule(cfg)`: the delta family (`solve_kind=TRIANGULAR`) gets `Schedule(state_in_tmem=True)`, everything else gets the bare `Schedule()`. Performance optima — `dual_cg_intra`, register splits, chunk sizes — are *not* silently defaulted; they live in named example schedules. See [The Engine](./the-engine.md#scheduling).

## Axis 3 — `Problem` (the call)

```python
@dataclass(frozen=True)
class Problem:
    d_k: int = 128; d_v: int = 128
    varlen: bool = False   # cu_seqlens varlen prefill
    gqa: bool = False      # grouped-query / grouped-value head broadcast
```

| Field | Default | Role |
|---|---|---|
| `d_k` | `128` | key/query head dimension |
| `d_v` | `128` | value head dimension |
| `varlen` | `False` | `cu_seqlens` variable-length prefill |
| `gqa` | `False` | grouped-query / grouped-value head broadcast |

These are inferred from the tensors in the common path; head counts (`h_q`, `h_v`), the state IO flags (`use_initial_state` / `store_final_state` / `enable_checkpoints`), `num_sm`, `device_index`, and `sm_arch` join them as constructor-bound facts in the `Binding`, not on the `Problem` itself (see [The Engine](./the-engine.md#binding-tensor-conventions)).

## Compose and project are inverses

`SSMKernelSpec.compose(ssm, schedule, problem)` is pure field copying (it iterates `fields(axis)` over all three and unpacks into the flat spec); the `.ssm` / `.schedule` / `.problem` properties are field selection (`_project`, which reads the spec's fields back into each axis dataclass). Composing then projecting round-trips exactly:

```python
spec = SSMKernelSpec.compose(cfg, sched, prob)
assert SSMKernelSpec.compose(spec.ssm, spec.schedule, spec.problem) == spec
```

When `schedule` or `problem` is omitted, `compose` substitutes the bare `Schedule()` / `Problem()`. This round-trip is asserted by the spec-snapshot check — it is the proof that the three public axes and the internal product never drift apart.

## Derived properties (read, never re-derived)

The kernel and planners read a const-expr basis off the spec instead of re-deriving facts in device code. The representative set:

- `eff_scale` — `scale` or $d_k^{-1/2}$.
- `has_chunk_solve` — whether a Phase-2 solve appears at all (`solve_kind is not NONE`); the only phase that comes and goes across variants.
- `gate_width` — magnitude-gate channels per token: $0$ (none) / $1$ (scalar) / $d_k$ (diagonal).
- `phase_width` — RoPE angle pairs ($d_k/2$) when `rotation`, else $0$.
- `is_complex_carry` — `rotation and gate_kind != NONE`.
- `state_rank` — delegates to `SSMConfig.state_rank` (see below).
- `has_gate` / `gate_is_scalar` / `gate_is_per_channel` — the magnitude-carry predicates (per-channel attaches as an operand prescale; scalar attaches post-GEMM).
- `solve_is_triangular` / `solve_is_iterative` / `delta_rank` — which solve, and the delta correction rank.
- `has_rotation`, `has_mimo` (`mimo_rank > 1`), `has_conv_tap`, `has_cross_chunk_halo` (the tap reaches one token back over the boundary), `is_ridge`, `has_feature_map`, `has_output_transform` — the carry/drive/readout presence flags.
- `num_carried_states` — the count of `STATE` roster rows carried across chunks *and* segments (Mamba-3 carries 4).

These are the named predicates the device const-expr forks switch on — read once, never recomputed in the kernel body.

### `state_rank` has one home

The carried-state coupling rank is defined *once*, on the math axis:

$$\textsf{state\_rank} \;=\; 1 \,+\, (\textsf{mimo\_rank} - 1) \,+\, \textsf{lowrank\_rank}.$$

The base $kv$ outer-product contributes $1$; each extra MIMO stream adds one; the additive low-rank correction adds its rank. The trapezoidal tap is a second drive *band* (it adds $0$) and rotation is a frame change (also $0$). `SSMKernelSpec.state_rank` delegates to `SSMConfig.state_rank` — it does not re-implement the arithmetic. The frontend IR (`ir.state_rank`) and the reference skeleton (`ChunkwiseSSMSkeleton.state_rank()`, summing each primitive's `state_rank_delta()`) each define their *own* copy of this number, and the layers are kept in agreement by **assertion** (`engine.lower` asserts the `SSMConfig` and IR values match), not by importing one into the others. See [The Pipeline](./pipeline.md#the-two-gates).

## The operand roster and the factor sites

Two methods turn the knobs into the kernel's concrete operand list. Both are pure functions of the knobs (plus the `extra_*` appendices), and both stay inside *closed vocabularies*.

### The closed vocabularies

```python
SITES = frozenset({                  # 15 attachment sites — the plug-and-play boundary
    "premap.q", "premap.k", "premap.v",                     # PREP — operand entry
    "score.pair", "score.row", "score.col",                 # SCORE — the [C×C] score-tile epilogue
    "score.mask", "score.const",
    "drive.k", "drive.v", "drive.scale", "state.carry",      # STATE — update operands + carry
    "readout.row", "readout.const", "out.transform",         # OUT — readout + epilogue
})

TRANSFORMS = frozenset({             # 10 factor-transform primitives
    "log2", "exp2", "neg", "cumsum",
    "suffix",                          # suffix: cs_last - cs_i
    "affine", "sigmoid", "softplus", "rmsnorm", "rotate",
})
```

A factor is computed from a roster operand by a chain drawn from `TRANSFORMS`; it attaches at one of the 15 `SITES`. The two vocabularies are the honest boundary of the surface:

> A new tensor bound at an *existing* site is **configuration**. A *new* site is **kernel work** — and so is a new transform, because a site is useless if the kernel cannot compute its factor.

### `operand_roster()` and `site_bindings()`

- `operand_roster() → tuple[Operand, ...]` — every tensor the variant brings beyond the $q/k/v/o$ substrate, derived from the knobs. A scalar gate adds a width-`1` `gate` STREAM (`transform=("log2","cumsum")`); a diagonal gate a width-`dk` `gate` STREAM (`("cumsum",)`, log-space arrival); a triangular solve a `beta` STREAM; rotation an `angles` STREAM + `angle_state` STATE; the tap `trap_gamma` / `trap_beta` STREAMs + `k_halo` / `v_halo` STATE; MIMO `k_extra` / `v_extra` STREAMs; ridge a `ridge_lambda` CONST. Every roster ends with the `s` STATE row (`"dv*dk"`, in `state_dtype`), then `extra_operands` is appended. `STREAM` rows imply a per-chunk load pipe; `CONST` rows load once per $(b,h)$ tile; `STATE` rows are carried across chunks *and* segments.
- `site_bindings() → tuple[SiteBinding, ...]` — *where* each factor attaches, derived by the commutation rule. Every roster begins with `score.mask` (causal), `score.const` (scale), `readout.const` (scale), then the knob-driven bindings, then `extra_bindings`.

`Operand(name, kind, width, dtype="float32", transform=())` carries a *symbolic* width (a string over `{dk, dv, r, 1}` that `elems()` evaluates against the spec's shapes), and `SiteBinding(site, operand=None, expr="")` names a site and the roster row that feeds it (`operand=None` for operand-less factors: masks, host scalars, feature maps). The `transform` and `expr` fields are review metadata (`compare=False`) — they do not enter dataclass equality.

::: definition The commutation rule
Where a factor attaches is determined by whether it commutes through the $q_i^\top(\cdot)k_j$ contraction (`docs/factor-sites.md`):
- **Scalar factors commute** ($\gamma I$): $\Gamma_i\Gamma_j^{-1}$ separates into $\exp(\mathrm{cs}_i - \mathrm{cs}_j)$, so it rides as a **post-GEMM epilogue factor** on the score tile (`score.pair`) or onto the V side (`drive.v`).
- **Per-channel factors do not commute**: $\mathrm{diag}(\lambda)$ must sit *inside* the $d_k$ contraction, so it is an **operand pre-scale** (`premap.q` / `premap.k`, `drive.k`).
- **Rotation is orthogonal**: $q_i^\top R_{i\Delta j} k_j = (R_i q_i)^\top(R_j k_j)$, so both sides are **pre-mapped** (`premap.q` and `premap.k`) with no score-tile factor at all.

So *lowering*, not the author, picks the site. This subsumes the `gate_kind`-implied attachment and makes the KDA-vs-GDN difference a derived realization rather than a special case.
:::

`validate()` checks that the roster and bindings stay inside those vocabularies: operand names are unique, every operand's `transform` chain is a subset of `TRANSFORMS`, every symbolic width evaluates, every binding's site is in `SITES`, and every binding that names an operand names a roster row that actually exists.

## The three gates: designed vs implementable vs implemented

A spec can be well-formed without being runnable. The spec separates *three* distinct facts, each its own method.

::: definition Designed / implementable / implemented
- **`is_designed()`** — a dataflow plan *derives* for this config on the default backend (`backend_for(DEFAULT.sm_arch).dataflow_for(self)` does not raise). The protocol exists; the math has a chunkwise schedule.
- **`implementability() → (ok, why)`** — device *bodies* exist for this config in the kernel. This is the single checklist the kernel constructor enforces (`FlexSSMPrefillForwardSm100.__init__` raises `NotImplementedError` with the reason), surfaced verbatim.
- **`is_implemented()`** — derived, not a list: `implementability()[0] and is_designed()`. A designed dataflow *and* existing bodies.
:::

`implementability()` rejects, in order:

1. **`solve_kind is TRIANGULAR`** but `lowrank_rank != 1` → `"rank-1 delta bodies only"`.
2. **`solve_kind is TRIANGULAR`** but `gate_kind` is not `SCALAR`/`DIAGONAL` → `"no delta gate body for gate_kind={...}"`.
3. **`solve_kind is NONE`** but `feature_map is not IDENTITY` → `"diagonal-family bodies need feature_map=identity (got {...}; host pre-maps pending)"`.
4. **`solve_kind is ITERATIVE`** (the `else`) → `"no kernel bodies for solve_kind=iterative"`.
5. **`score_build is not TCGEN05`** → `"subchunk mma.sync score build not implemented"`.
6. **`output_transform is not NONE`** → `"output_transform={...} epilogue not implemented"`.

If none fire, it returns `(True, "")`.

These are surfaced, never silent. `prefill_runner` checks `implementability()` and the dataflow *before* touching the compile machinery, so an unsupported variant raises `NotImplementedError(f"{spec.name}: {why}")` rather than failing deep in a lock. A variant can therefore lower cleanly to a spec, pass design, and still be honestly reported as "not implemented yet" — which is exactly the live status table in the [Variant Zoo](../variants/zoo.md).

`validate()` is the separate well-formedness gate (run on construction-time checks, mirroring the frontend's rejections): `chunk_size` / `d_k` / `d_v` must be positive multiples of 8; `mimo_rank >= 1`; rotation needs an even `d_k`; `lowrank_rank >= 1` iff `solve_kind is TRIANGULAR` (the additive low-rank correction is exactly what induces the triangular solve); and the roster/binding vocabulary checks above. A `RIDGE` readout additionally forbids rotation and a low-rank carry (both would yield an indefinite Gram), and induces `SolveKind.ITERATIVE`.

## Where to go next

- **[The Engine](./the-engine.md)** — how a spec is bound, compiled, cached, and gated.
- **[The Pipeline](./pipeline.md)** — where the spec sits in the end-to-end journey.
- **[The Derivation Stack](../kernel/derivation-stack.md)** — how the spec's knobs derive load pipes, memory tables, and the dataflow.
- **[The Recurrence Model](../concepts/recurrence-model.md)** — the generators behind the math axis.
