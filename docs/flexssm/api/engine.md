---
title: Engine API
description: The runtime surface — the machine verbs, the IR→spec lowering, the cached kernel runner, the tensor binding, and the spec types.
---

# {{ $frontmatter.title }}

The engine is the layer beneath authoring: it takes an admissible [`Recurrence`](./frontend.md#recurrence) and runs it on a Blackwell (SM100) kernel. Where the [frontend](./frontend.md) decides *what* a variant computes, the engine decides *how* — lowering the math to an [`SSMConfig`](#ssmconfig), composing it with a schedule and a problem into an [`SSMKernelSpec`](#ssmkernelspec), and compiling a cached runner. See [The Pipeline](../architecture/pipeline.md) for the full journey and [The Spec](../architecture/the-spec.md) / [The Engine](../architecture/the-engine.md) for the design.

You usually reach this surface through `crec.prefill(...)` (see [`CompiledRecurrence`](./frontend.md#machine-verbs)); the verbs below are the functions that shorthand calls.

## Verbs

`flexssm.engine.verbs` — prefill / backward / decode / verify behind an authored recurrence. Only **`prefill`** and **`verify`** are implemented; `backward` and `decode` are reserved and raise `NotImplementedError`.

### `prefill`

```python
def prefill(
    crec,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    state: Tensor | None = None,
    schedule: Schedule | None = None,
    cu_seqlens: Tensor | None = None,
    out: Tensor | None = None,
    final_state: Tensor | None = None,
    scale: float | None = None,
    verify: bool = True,
    **coeffs,
) -> tuple[Tensor, Tensor]
```

Run the recurrence's prefill kernel. Lowers `crec.ir` to a spec for the call's problem shape, gates the spec's *first* compile against the fp64 oracle, binds the user tensors, and launches. Returns `(o, S_final)`.

**Tensor surface** — dense or packed:

- **dense** — `q`/`k`/`v` are `(B, T, H, d)`, `out` is `(B, T, H, d_v)`. `T` must be divisible by the schedule's `chunk_size`.
- **packed (varlen)** — `q`/`k`/`v` are `(N, H, d)` and require `cu_seqlens` `(num_seqs + 1,)`.
- **states** — `(num_seqs, H, d_v, d_k)`, in $S^\top$ (value-major) layout.

**Parameters**

- **`crec`** — a [`CompiledRecurrence`](./frontend.md#compiledrecurrence) (its `.ir` and `.__name__` are read).
- **`state`** — optional initial state.
- **`schedule`** — an explicit [`Schedule`](#schedule); defaults to the structure-keyed safe schedule.
- **`out` / `final_state`** — FlashAttention output convention: allocated when absent, written in place and returned when given. (The training path allocates its own outputs, so these must be dropped when grad is required.)
- **`scale`** — readout pre-scale override; defaults to the spec's `eff_scale`.
- **`verify`** — gate the first compile of each spec against the oracle (default `True`). A failed gate raises; a missing oracle warns and runs ungated.
- **`**coeffs`** — authored coefficients under their names, in the recurrence's domains (`decay(g)` means log-domain `g`). The delta family needs `beta=` (the rank-1 write scale, width-1 per token). Leftover keys with no kernel operand raise `TypeError`.

::: aside Autograd
The gradient surface is wired through an internal `_Prefill` autograd function, but `backward` raises `NotImplementedError` until the certified-adjoint replay lands. Train through the reference instead — call the recurrence itself (`crec(q, k, v, …)`), which is differentiable end to end — or run `prefill` under `torch.no_grad()`.
:::

### `verify`

```python
def verify(crec, spec: SSMKernelSpec | None = None) -> dict
```

Run the verification tower on demand: the **faithfulness** gate (authored math vs. the chunkwise reference, when a literal function is available) and the **kernel oracle** gate (reference vs. kernel). Returns a report dict; a failed oracle gate raises `RuntimeError`. When `spec` is omitted it is lowered from `crec.ir`. See the [faithfulness gate](../authoring/faithfulness-gate.md).

### Reserved verbs

```python
def backward(crec, *args, **kwargs)   # raises NotImplementedError
def decode(crec, *args, **kwargs)     # raises NotImplementedError
```

- **`backward`** — the reserved explicit-adjoint surface (dq/dk/dv output args, FlashAttention-style). It lands with the certified-adjoint replay; until then the recurrence is differentiable through the reference.
- **`decode`** — the reserved single-token surface: `(o_t, state)` with the state updated in place. The SM100 decode kernel does not exist yet.

## Lowering

`flexssm.engine.lower` — `Recurrence` → `SSMConfig`: the math axis of the kernel spec. Lowering is a rebinding, not a translation — each admissible generator maps to a knob, total over the IR the frontend admits. (The one exception is DeltaProduct, which has no `SSMConfig` knob yet and is rejected with its theory anchor.) Torch-free.

```python
def lower(rec: Recurrence, *, name: str | None = None) -> SSMConfig
```

Normalize the IR and map its generators to the [`SSMConfig`](#ssmconfig) knobs (`gate_kind`, `rotation`, `solve_kind`, `lowrank_rank`, `mimo_rank`, `conv_tap`, `feature_map`, `readout`, …). Asserts that the spec's `state_rank` agrees with the IR's — both lowerings must agree on the facts that budget the kernel.

```python
def lower_to_spec(
    rec: Recurrence,
    schedule: Schedule | None = None,
    problem: Problem | None = None,
    *,
    name: str | None = None,
) -> SSMKernelSpec
```

The fully-bound spec: lowered math × schedule × problem. Defaults to the structure-keyed safe schedule (`default_schedule(cfg)`) when none is given. This is what `prefill` calls per problem shape.

## Compile

`flexssm.engine.compile` — `SSMKernelSpec` → a cached, callable runner. The compile is cache-keyed on `(spec, binding)`: an in-memory dict over an AOT `.o` disk cache (load ~1 ms vs. re-JIT), fingerprinted over the FlexSSM + quack sources and the cutlass/tvm-ffi versions so stale artifacts self-invalidate.

```python
@functools.cache
def prefill_runner(spec: SSMKernelSpec, binding: Binding) -> PrefillRunner
```

Compile once per `(spec, binding)` — shared with other processes via the disk cache — and return the runner. **Raises `NotImplementedError`** when the kernel has no bodies for this spec: it checks [`spec.implementability()`](#implementability-tuple-bool-str) and the backend's dataflow up front, so the failure surfaces with a clear message rather than a lock fallback.

### `PrefillRunner`

```python
class PrefillRunner:
    def __init__(self, spec: SSMKernelSpec, binding: Binding, compiled: object, num_sm: int): …

    def __call__(
        self,
        q: Tensor, k: Tensor, v: Tensor, out: Tensor, cu_seqlens: Tensor,
        *,
        gate: Tensor | None = None,
        beta: Tensor | None = None,
        angles: Tensor | None = None,
        trap_gamma: Tensor | None = None,
        trap_beta: Tensor | None = None,
        initial_state: Tensor | None = None,
        final_state: Tensor | None = None,
        checkpoints: Tensor | None = None,
        cu_checkpoints: Tensor | None = None,
        checkpoint_every_n_tokens: int = 0,
        scale: float | None = None,
    ) -> None
```

A compiled prefill kernel bound to one `(spec, binding)`. It owns its tensormap workspace and runs on torch's current stream (the tvm-ffi env stream). Writes its result into `out` / `final_state` in place; `scale` defaults to `spec.eff_scale`. The per-variant operand tensors (`gate`, `beta`, `angles`, `trap_*`) are supplied by the binder according to the spec's roster.

## Binding

`flexssm.engine.bind` — the one room where tensor conventions live. The layout contract is token-major varlen packing (the FlashInfer convention); the gate-domain split (scalar arrives decay-space, per-channel arrives natural-log space) lives here too.

### `Binding`

```python
@dataclass(frozen=True)
class Binding:
    problem: Problem
    h_q: int
    h_v: int
    use_initial_state: bool
    store_final_state: bool
    enable_checkpoints: bool
    num_sm: int
    device_index: int
    sm_arch: str
```

The **compile identity**: the Problem axis plus the constructor-bound runtime facts. Same spec + same binding ⇒ the same compiled artifact — it *is* the cache-key boundary (compilation uses zero-memory fake tensors, so the token dim is symbolic and one compiled runner serves any length).

```python
@classmethod
def from_tensors(
    cls,
    spec: SSMKernelSpec,
    q: Tensor,
    v: Tensor,
    *,
    initial_state: Tensor | None,
    final_state: bool,
    checkpoints: bool = False,
) -> Binding
```

Build a `Binding` from the actual tensors: reads the head counts and the device's SM count/arch, and checks `(d_k, d_v)` against the spec (mismatch raises `ValueError`).

## Spec types

`flexssm.kernels.config` — the three public axes of a variant and their product. Pure Python (no DSL / no cutlass import), so the whole interface is inspectable off-GPU. The kernel reads `spec.*` under `cutlass.const_expr`, so each `cute.compile` bakes one concrete specialization. See [The Spec](../architecture/the-spec.md).

::: definition The three axes
$$\texttt{SSMKernelSpec} = \texttt{SSMConfig} \times \texttt{Schedule} \times \texttt{Problem}$$
the variant's **mathematics** (what a `Recurrence` lowers to) × **how** the kernel realizes it (residency, dtypes, register splits) × **what** a call binds (shapes and runtime facts). `compose` and the `.ssm` / `.schedule` / `.problem` projections are inverses.
:::

### `SSMConfig`

```python
@dataclass(frozen=True)
class SSMConfig:
    gate_kind: GateKind = GateKind.NONE       # magnitude carry 𝕊/𝔻 (rotation is its own knob)
    rotation: bool = False                    # ℝot generator: data-dependent RoPE carry (Mamba-3)
    solve_kind: SolveKind = SolveKind.NONE
    lowrank_rank: int = 0                     # rank r of the additive low-rank (delta) correction
    mimo_rank: int = 1                        # R: number of (k,v) drive streams (1 = base substrate)
    conv_tap: bool = False                    # trapezoidal 2-tap drive (1-token cross-chunk halo)
    feature_map: FeatureMap = FeatureMap.IDENTITY
    readout: ReadoutKind = ReadoutKind.LINEAR
    output_transform: OutputTransform = OutputTransform.NONE
    scale: float | None = None                # None -> d_k ** -0.5
    extra_operands: tuple[Operand, ...] = ()
    extra_bindings: tuple[SiteBinding, ...] = ()
    name: str = "ssm"
```

The variant's mathematics — what a `Recurrence` lowers to. **Two recurrences with the same `SSMConfig` are the same variant.** The knobs are the generator algebra made compile-time; `extra_operands`/`extra_bindings` carry the variant-specific roster rows the knobs don't imply (q/k biases, MIMO mixers, the z-gate). See [Composability](../concepts/composability.md).

- **`state_rank`** (property) — the carried-state coupling rank: $1$ (base kv outer) $+$ extra MIMO streams $+$ low-rank (delta) rank. The trapezoidal tap and rotation add 0. This must match the frontend's `state_rank` (asserted at lower time).

### `Schedule`

```python
@dataclass(frozen=True)
class Schedule:
    chunk_size: int = 64
    io_dtype: str = "bfloat16"
    acc_dtype: str = "float32"
    state_dtype: str = "float32"
    inverse_dtype: str = "float16"
    score_build: ScoreBuild = ScoreBuild.TCGEN05
    cumsum_on_device: bool = False     # False: host precomputes cumsum(g); True: in-kernel scan
    state_in_tmem: bool = False        # False: state in registers; True: TMEM-resident RMW
    dual_cg_intra: bool = False
    num_regs_cg_intra: int = 224
    num_regs_cg_inter: int = 256
    num_regs_aux: int = 24
    is_persistent: bool = True
```

How the kernel realizes a variant — defaultable from structure, overridable wholesale; **never changes what is computed**, only how. Residency (state in registers vs. TMEM), the cumsum site, dtypes, and per-warp-class register splits live here.

### `Problem`

```python
@dataclass(frozen=True)
class Problem:
    d_k: int = 128
    d_v: int = 128
    varlen: bool = False    # cu_seqlens varlen prefill
    gqa: bool = False       # grouped-query / grouped-value head broadcast
```

What a call binds: shapes and runtime facts, inferred from the tensors in the common path.

### `SSMKernelSpec`

```python
@dataclass(frozen=True)
class SSMKernelSpec:
    # the flattened union of the three axes' fields (chunk_size, d_k, d_v, dtypes,
    # gate_kind, rotation, solve_kind, lowrank_rank, mimo_rank, conv_tap, feature_map,
    # readout, output_transform, score_build, residency knobs, extra_operands/bindings, name)
    …
```

The frozen product of the three axes — the planners' sole input. Field names and defaults mirror the axes exactly, so composing is field copying and projecting is field selection.

**Key methods and properties**

```python
@classmethod
def compose(cls, ssm: SSMConfig, schedule: Schedule | None = None, problem: Problem | None = None) -> SSMKernelSpec
```

The product of the three axes (pure field copying), such that `compose(spec.ssm, spec.schedule, spec.problem) == spec`. The `.ssm` / `.schedule` / `.problem` properties are its inverse projections.

```python
@property
def state_rank(self) -> int
```

Delegates to the math axis (`self.ssm.state_rank`) — the single home of this derivation: $1 + (\text{mimo\_rank} - 1) + \text{lowrank\_rank}$.

```python
def implementability(self) -> tuple[bool, str]
```

Whether device **bodies** exist for this config in the kernel — the single source `prefill_runner` enforces (it raises `NotImplementedError` with the returned reason). Returns `(True, "")` when implementable, else `(False, reason)`. Today: rank-1 delta only; the delta gate must be scalar or diagonal; the diagonal family needs `feature_map=identity`; no iterative-solve bodies; `score_build` must be TCGEN05; and `output_transform` must be NONE. Distinct from `is_designed()` (a dataflow derives) and `is_implemented()` (designed *and* bodies exist).

Other derived helpers worth knowing: `eff_scale` ($d_k^{-0.5}$ unless overridden), `has_chunk_solve`, `gate_width` / `phase_width`, `is_complex_carry`, `operand_roster()` / `site_bindings()` (the derived per-variant tensor roster and where each factor attaches), `validate()` (structural well-formedness + cross-knob compatibility), and `describe()` (a human-readable summary).

::: aside Enums
The knob enums make the generator algebra compile-time: `GateKind` (NONE / SCALAR / DIAGONAL), `SolveKind` (NONE / TRIANGULAR / ITERATIVE), `FeatureMap` (IDENTITY / ELU_P1 / L2NORM), `ReadoutKind` (LINEAR / RIDGE), `OutputTransform` (NONE / ADD_D / GATE / NORM), `ScoreBuild` (TCGEN05 / SUBCHUNK_MMA_SYNC), and `OperandKind` (STREAM / CONST / STATE).
:::

## See also

- [The Pipeline](../architecture/pipeline.md) — recurrence → spec → kernel, end to end.
- [The Spec](../architecture/the-spec.md) — the three-axis design in depth.
- [The Engine](../architecture/the-engine.md) — lowering, scheduling, binding, compiling.
- [Frontend API](./frontend.md) — the authoring surface that produces the IR this engine runs.
