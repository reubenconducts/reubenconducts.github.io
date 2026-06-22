---
title: Frontend API
description: The public authoring surface — the two front doors, the DSL ops, the declarative constructors, and the compiled recurrence they produce.
---

# {{ $frontmatter.title }}

Everything you import from `flexssm.frontend` lives here. It is the recurrence-*authoring* surface: you describe the math, it proves a chunkwise form exists (or rejects with a theory-grounded reason), and hands back a runnable [`CompiledRecurrence`](#compiledrecurrence). The package root stays torch-free to import — only running a compiled recurrence pulls in PyTorch.

There are **two front doors**, and they produce the **same IR** ([`Recurrence`](#recurrence)). Pick by taste — see [The Two Doors](../authoring/two-doors.md):

```python
from flexssm.frontend import recurrence, decay, outer    # traced door
from flexssm.frontend import build, DiagonalGate, Outer   # declarative door
```

This page is a reference. For the *narrative* on each DSL op (what it means, when to reach for it), see the [DSL Reference](../authoring/dsl-reference.md); for the IR it builds, see [The Recurrence Model](../concepts/recurrence-model.md).

## Front doors

### `recurrence`

```python
def recurrence(fn=None, *, output_mod=None) -> CompiledRecurrence
```

The traced front door. Decorate `def rec(S, q, k, v, *, …)` — a single timestep written as math on a symbolic state `S` — and get back a [`CompiledRecurrence`](#compiledrecurrence). Supports both the bare `@recurrence` and the parametrized `@recurrence(output_mod=…)` forms.

- **`output_mod`** — an optional per-token post-readout transform (a callable `output_mod(o, *, q, k, v, **coeffs)`). It is admissible *by position*: applied after the chunkwise machinery produces $o_t$, identically by the reference and the kernel, with no feedback into $S$. Only the **state update** must be affine; the readout is unconstrained.

Tracing is lazy — it happens the first time you touch [`.ir`](#compiledrecurrence-ir-recurrence) or [`.verdict`](#compiledrecurrence-verdict-verdict), or call the recurrence. An inadmissible body raises [`TraceError`](#traceerror).

### `build`

```python
def build(
    transition=None,
    drive=None,
    readout=None,
    feature_map=None,
    name="recurrence",
    scale=None,
    extras=(),
    output_mod=None,
) -> Recurrence
```

The declarative front door. Assemble a [`Recurrence`](#recurrence) from builder parts, then call [`.compile()`](#recurrence-compile) on it.

- **`transition`** — a single generator node, a tuple of nodes, or a `Transition`. Generator nodes come from [`DiagonalGate`](#declarative-constructors) / [`ScalarGate`](#declarative-constructors) / [`RotationGate`](#declarative-constructors) / [`Delta`](#declarative-constructors) / [`DeltaR`](#declarative-constructors). Defaults to the empty (identity) transition.
- **`drive`** — a [`Outer`](#declarative-constructors) `DriveStream`, a tuple of them, or a `Drive`. Defaults to a single rank-1 substrate `Outer()`.
- **`readout`** — a [`Inner`](#declarative-constructors) or [`Ridge`](#declarative-constructors) `Readout`. Defaults to `Inner("q")`.
- **`extras`** — a [`Bind`](#config-direct-extras) (or tuple) of config-direct site bindings; see [`Bias`](#config-direct-extras) / [`Output`](#config-direct-extras).
- **`output_mod`** — same as on `recurrence` above.

`build` normalizes the result (derives the solver, folds the scale), so what you get back is a checked, ready-to-`compile()` IR.

### `compile_recurrence`

```python
def compile_recurrence(source, *, check: bool = True, **gate_kwargs) -> CompiledRecurrence
```

One-call entry that accepts *either* door's output — an authored function (from `@recurrence`) or a [`Recurrence`](#recurrence) IR (from `build`). Traces/lowers and, by default, runs the numerical [faithfulness gate](../authoring/faithfulness-gate.md). Pass `check=False` to bypass the gate (escape hatch). An IR-sourced compile has no literal source function, so its gate is skipped — the IR is taken as authoritative.

## DSL ops

These are the symbols you write *inside* a `@recurrence` body. Each is documented narratively in the [DSL Reference](../authoring/dsl-reference.md); the signatures and one-line semantics follow.

::: aside One vocabulary, four generators
The carry ops (`decay`, `scalar`, `rotate`) and the low-rank reading of `outer` are exactly the four product-closed [generators](../concepts/recurrence-model.md) — scalar, diagonal, rotation, low-rank — that span the cheaply-chunkable class. That shared backbone is what makes authoring a handful of ops.
:::

### Carry ops

```python
def decay(g)     -> Carry   # diag(exp(g)) per-channel magnitude carry (𝔻); g is a LOG-domain gate
def scalar(a)    -> Carry   # a·I shared-across-channels scalar carry (𝕊)
def rotate(theta) -> Carry  # R(theta) frame-rotation carry (ℝot); data-dependent RoPE
```

A carry left-multiplies the entering state: `decay(g) * S`, `scalar(a) * S`, `rotate(theta) * S`. `decay` takes a log-domain gate (applied as $e^{g}$); for a scalar shared across channels use `scalar`.

### Drive / low-rank

```python
def outer(a, b) -> Term
```

The outer product $a \otimes b$. Its meaning depends on its operands:

- two input vectors — a **drive** summand (a KV-write into $B_t$), e.g. `outer(k, v)`.
- one operand being a state contraction `α @ S` — a **low-rank correction** $a \otimes (\alpha^\top S)$ ($\mathbb{L}_r$), e.g. `outer(k, beta * (k @ S))`. The contraction must read the *entering* state $S$, not a transformed one.

### Output

```python
def output(o, *, gate=None, norm=None, skip=None) -> Output
```

The post-readout transform returned in place of the bare `q @ S`. `o` is the linear readout; `gate` adds a per-token z-gate (optionally RMSNorm'd when `norm` is set) and `skip` a per-head $D\cdot x$ residual. `gate`/`skip` are coefficient `InputVec`s whose declared kind/width/dtype become the roster operand. See [Authoring Extras](../authoring/extras.md).

### Feature maps

```python
def elu_p1(x)   # elu(x)+1 premap on q/k
def l2norm(x)   # x/‖x‖ premap on q/k
```

Elementwise pre-maps on the query/key vectors. They do not change the transition structure $A_t$ — they lift to a `FeatureMapNode`.

### Coefficient declarations

```python
def stream(width: str = "Dk", dtype: str = "float32") -> CoeffDecl
def const(width: str = "Dk", dtype: str = "float32")  -> CoeffDecl
```

Used as `@recurrence` signature *defaults* to type a coefficient parameter so it lowers to an exact roster row, e.g. `def rec(S, q, k, v, *, g=stream("Dk"), d_skip=const("1")): …`.

- **`stream`** — a per-token coefficient (loaded per chunk; gets a pipe).
- **`const`** — a per-head learned coefficient (loaded once per $(b,h)$ tile).

### Data-dependent matrices

```python
def dense(name)  -> MatrixVec   # a dense data-dependent transition matrix
def banded(name) -> MatrixVec   # a banded one
```

These exist to mark the **inadmissible boundary**: `dense(M) @ S` and `banded(M) @ S` raise [`TraceError`](#traceerror) with the theory anchor (a generic $d\times d$ carry has no cheap generator). They make the boundary explicit rather than letting a generic matmul slip through.

## Declarative constructors

The builder vocabulary for the `build(...)` door. Each returns an IR node consumed by `build`'s `transition` / `drive` / `readout` arguments.

### Transition generators

```python
def DiagonalGate(key, complex_pair: bool = False) -> Diagonal   # diag(a_t) per-channel decay (𝔻)
def ScalarGate(key)                               -> Scalar     # a_t·I scalar decay (𝕊)
def RotationGate(key)                             -> Rotation   # R(theta_t) frame rotation (ℝot)
def Delta(erase, write, n_steps: int = 1)         -> LowRank    # rank-1 additive correction
def DeltaR(pairs)                                 -> LowRank    # rank-r correction from (erase, write) pairs
```

- **`DiagonalGate`** — `complex_pair=True` halves the gate width to `Dk//2` (the complex/paired form).
- **`Delta`** — `n_steps > 1` makes it a DeltaProduct (product of householders, sequence-expanded). `erase`/`write` are coefficient keys.
- **`DeltaR`** — `pairs` is an iterable of `(erase, write)` key pairs; rank = number of pairs, solved as one joint $C\cdot r$ solve.

### Drive and readout

```python
def Outer(k="k", v="v", scale=None, tap: int = 0, source: str = "kv") -> DriveStream
def Inner(q="q")                                                      -> Readout
def Ridge(q="q", lamb="lamb")                                         -> Readout
```

- **`Outer`** — one outer-product drive summand $(\text{scale}\cdot k)\otimes v$. `source="kv"` uses the substrate q/k/v; a named source uses captured arrays (MIMO). `tap=-1` is a one-token-shifted (trapezoidal) stream.
- **`Inner`** — the linear readout $o_t = q\cdot S_t$ ($C_t$).
- **`Ridge`** — the MesaNet ridge readout $o_t = ((h_{kk}+\lambda I)^{-1} q_t)^\top h_{kv}$. This is a frontier readout; it cannot compose with a rotation or low-rank carry (see [`RecurrenceError`](#recurrenceerror)).

## Config-direct extras

Coefficients attached at named kernel sites that are *configuration*, not generators of $A_t$ (q/k biases, the z-gated output, D-skip). Usable from either door via `build(..., extras=…)`. See [Authoring Extras](../authoring/extras.md).

```python
@dataclass(frozen=True)
class Bind:
    coeff: str | None          # operand name (== the @recurrence arg / prim_inputs key); None for operand-less
    site: str | None = None    # "premap.q" | "premap.k" | "premap.v" | "out.transform"; None for operand-only
    kind: str = "stream"       # "stream" (per-token) | "const" (per-head learned)
    width: str = "Dk"          # symbolic, over {Dk, Dv, r, 1}
    dtype: str = "float32"
    expr: str = ""             # human-readable note (review only)

def Bias(**inputs) -> tuple[Bind, ...]    # per-head premap biases: Bias(q="q_bias", k="k_bias")
def Output(gate=None, norm=None, skip=None) -> tuple[Bind, ...]   # z-gate (opt. RMSNorm) + D·x skip
```

- **`Bind`** — one coefficient at one kernel site. Three shapes: coeff + site (operand *and* binding), coeff only (operand-only, e.g. a MIMO mixer weight), or site only (an operand-less factor like a mask).
- **`Bias`** — per-head additive biases at `premap.<input>`, applied before the carry.
- **`Output`** — the post-readout transform: an optional per-token gate (z-gated, optionally RMSNorm'd) and a per-head $D\cdot x$ skip.

## Introspection

### `Recurrence`

```python
@dataclass(frozen=True)
class Recurrence:
    transition: Transition
    drive: Drive
    readout: Readout
    solver: Solver = …
    feature_map: FeatureMapNode | None = None
    name: str = "recurrence"
    scale: float | None = None
    extras: tuple[Bind, ...] = ()
    output_mod: object = None
```

The single canonical affine-in-state IR both doors produce. It is the executable form of $S_t = A_t S_{t-1} + B_t,\; o_t = C_t S_t$ — see [The Recurrence Model](../concepts/recurrence-model.md). Key methods:

```python
def normalize(self) -> Recurrence       # derive solver, fold scale, validate v1 invariants
def describe(self) -> str               # one-line A_t / B_t / C_t / solver summary
def compile(self, *, check: bool = True, **gate_kwargs) -> CompiledRecurrence   # ← the build door's run path
```

<a id="recurrence-compile"></a>`Recurrence.compile()` is the declarative door's equivalent of compiling a traced `@recurrence`; it routes to [`compile_recurrence`](#compile_recurrence). Because an IR built directly has no literal source function, the faithfulness gate is skipped and the IR is authoritative.

### `classify` and `Verdict`

```python
def classify(rec: Recurrence) -> Verdict
```

Turns an IR into a human-readable classification — **free**, pure Python, no torch or GPU. Tells you which kernel class the variant lowers to before you compile.

```python
@dataclass
class Verdict:
    admissible: bool
    generators: list[str]
    drive: str
    readout: str
    solver: str
    state_rank: int
    primitives: list[str]
    kernel_class: str
    # on rejection:
    reason: str
    op: str
    theory_ref: str
```

Stringifying a `Verdict` prints the admissible summary (generators, drive, readout, solver, state_rank, primitives, kernel class) or — for an inadmissible recurrence — the offending op, the reason, and a pointer into the theory.

### Enums

```python
class Domain(Enum):       REAL_NONNEG | UNIT_COMPLEX | COMPLEX   # spectral domain of a diag/rotation generator
class ReadoutKind(Enum):  LINEAR | RIDGE                          # C_t: inner product vs. ridge (MesaNet)
class SolverKind(Enum):   NONE | TRIANGULAR | ITERATIVE           # chunk-local solve: none / UT-transform / CG
```

- **`Domain`** — the spectral domain of a diagonal/rotation generator: real non-negative ($\mathbb{D}$/$\mathbb{S}$), unit-complex (pure rotation), or complex (decay + rotation, Mamba-3).
- **`ReadoutKind`** — `LINEAR` is the universal substrate readout $q^\top S$; `RIDGE` is the MesaNet Gram-inverse readout.
- **`SolverKind`** — derived from structure: `NONE` (diagonal family), `TRIANGULAR` (delta/DPLR, induced by any low-rank generator), `ITERATIVE` (ridge/CG).

## Error types

All rejections subclass [`RecurrenceError`](#recurrenceerror) — catch that one type to handle a rejection from either door.

### `RecurrenceError`

```python
class RecurrenceError(Exception):
    def __init__(self, message, *, op="", theory_ref=""): …
    # attributes: .message, .op, .theory_ref
```

The base rejection type, raised by both front doors. Carries the offending `op` and a `theory_ref` anchor (into the theory) so the verdict is actionable. The declarative builder raises this directly (e.g. a ridge readout composed with a rotation or low-rank carry; a DeltaProduct combined with a rank>1 correction).

### `TraceError`

```python
class TraceError(RecurrenceError): …
```

The **traced** door's `RecurrenceError`, raised when an authored body steps outside the chunkwise-admissible class (or composes admissible pieces no primitive realizes) — e.g. `S * S` (quadratic in state), `M @ S` for a dense/banded matrix, a carry wrapping a drive, or a nonlinear op on `S`.

### `LoweringError`

```python
class LoweringError(Exception): …
```

Raised on the compile path when the IR cannot lower to the reference primitives. Exposed lazily (its module imports torch).

### `FaithfulnessError`

```python
class FaithfulnessError(Exception): …
```

Raised by the [faithfulness gate](../authoring/faithfulness-gate.md) when the chunkwise lowering does not reproduce the literal authored recurrence on random fp64 inputs — a mismatch raises rather than returning a wrong answer. Exposed lazily (its module imports torch).

## `CompiledRecurrence`

The runnable object both `@recurrence` and `compile_recurrence` return. It lazily traces, lowers, gate-checks, and runs the chunkwise kernel.

<a id="compiledrecurrence-ir-recurrence"></a>
### Properties

```python
@property
def ir(self) -> Recurrence      # the traced/sourced IR (traces lazily; raises TraceError if inadmissible)

@property
def verdict(self) -> Verdict    # classify(self.ir); an inadmissible recurrence yields a rejection Verdict
```

<a id="compiledrecurrence-verdict-verdict"></a>Reading `.verdict` is free — it traces and classifies but touches no GPU.

### `compile`

```python
def compile(self, check: bool = True, **gate_kwargs) -> CompiledRecurrence
```

Trace → lower → (by default) run the numerical [faithfulness gate](../authoring/faithfulness-gate.md). Raises [`TraceError`](#traceerror) if structurally inadmissible, or [`FaithfulnessError`](#faithfulnesserror) if the chunkwise lowering does not reproduce the literal recurrence. The gate needs a literal authored function, so it is skipped for an IR-sourced compile and for the ridge (MesaNet) frontier. Pass `check=False` to bypass it.

### `__call__`

```python
def __call__(self, q, k, v, *, chunk_size, initial_state=None, **coeffs) -> tuple[Tensor, Tensor]
```

Run the **validated PyTorch reference** chunkwise kernel — works on any device, CPU included. Returns `(o, S)`: the per-position readout and the final state. The first call lazily compiles *with* the faithfulness gate, so an unfaithfully-lowered recurrence is rejected before it can produce a wrong result. Authored coefficients arrive under their names via `**coeffs` (e.g. `gk=…`).

### Machine verbs

The engine-backed surface. Each lazily imports `flexssm.engine.verbs` to stay torch-free until run — see the [Engine API](./engine.md) for full signatures.

```python
def prefill(self, q, k, v, **kwargs)   -> tuple[Tensor, Tensor]   # SM100 fused prefill kernel
def verify(self, **kwargs)             -> dict                    # faithfulness + kernel oracle gates
def backward(self, *args, **kwargs)    # reserved — raises NotImplementedError
def decode(self, *args, **kwargs)      # reserved — raises NotImplementedError
```

- **`prefill`** — lowers → schedules → binds → launches the Blackwell kernel; the fp64 oracle gate is on by default. Returns `(o, S_final)`. Shorthand for [`verbs.prefill`](./engine.md#prefill).
- **`verify`** — runs the verification tower on demand: authored math vs. reference (faithfulness), and reference vs. kernel (the oracle gate).
- **`backward` / `decode`** — reserved surfaces (explicit adjoint; single-token decode). They raise `NotImplementedError` today — the recurrence itself is differentiable, so train through `__call__`.

## See also

- [The Two Doors](../authoring/two-doors.md) — traced vs. declarative authoring.
- [DSL Reference](../authoring/dsl-reference.md) — every op, with intent and examples.
- [The Recurrence Model](../concepts/recurrence-model.md) — the affine-in-state IR these symbols build.
- [Engine API](./engine.md) — the runtime surface the machine verbs reach into.
