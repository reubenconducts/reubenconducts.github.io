---
title: The Two Doors
description: The traced @recurrence door and the declarative build() door — two authoring surfaces that normalize to the same affine-in-state IR.
---

# {{ $frontmatter.title }}

FlexSSM gives you **two ways in** to author a variant, and they meet at the same place. You can write the recurrence as ordinary math on a symbolic state — the **traced** `@recurrence` door — or you can assemble it from named constructors — the **declarative** `build(...)` door. Both produce the *identical* canonical [`Recurrence` IR](../concepts/recurrence-model.md), lower to the same primitives, and compile to the same kernel. Which door you reach for is a matter of taste.

::: aside One IR, two front doors
The whole point of the authoring surface is that it has a single canonical target. A traced function and a `build(...)` call that describe the same variant produce IRs that compare equal — the test suite checks exactly this (builder ≡ traced equivalence). So nothing downstream — lowering, the [faithfulness gate](./faithfulness-gate.md), the kernel — ever needs to know which door you came through.
:::

## At a glance

The same variant — Gated Linear Attention — through each door:

::: code-group

```python [Traced — <code>@recurrence</code>]
from flexssm.frontend import recurrence, decay, outer

@recurrence
def gla(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)   # gated carry + KV-write drive
    return S, q @ S                   # linear readout
```

```python [Declarative — <code>build()</code>]
from flexssm.frontend import build, DiagonalGate, Outer, Inner

gla = build(
    transition=DiagonalGate("gk"),    # diag(exp(gk)) magnitude carry
    drive=Outer("k", "v"),            # the KV-write drive B_t
    readout=Inner("q"),               # linear readout o_t = q · S_t
)
```

:::

Both compile to the same kernel. The sections below unpack each door and show how to run them.

## Door 1 — traced `@recurrence`

This is the primary, [FlexAttention](/posts/flex-bwd)-style surface. You write **one timestep** of the recurrence as a Python function on a symbolic state `S` and the per-token input vectors `q`, `k`, `v` (plus any coefficients):

```python
from flexssm.frontend import recurrence, decay, outer

@recurrence
def gla(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)   # gated carry + KV-write drive
    return S, q @ S                   # linear (inner-product) readout
```

The `@recurrence` decorator does not run your function on tensors. It runs it **once on symbolic inputs**: `S` is a typed `LinearState`, `q`/`k`/`v` are typed `InputVec`s, and the operators you compose (`decay`, `outer`, `@`) are overloaded to *record structure* rather than compute. The tracer reads the recorded structure off as a `Recurrence`. The function signature is fixed — it must begin `(S, q, k, v, *, <coeffs>)` — and must `return S_new, o`.

Because the allowed operations on `S` *are* the [admissible generators](../concepts/admissibility.md), an illegal step (say `relu(S)`, or `S @ S`) raises a `TraceError` at trace time — the rejection *is* the verdict.

## Door 2 — declarative `build(...)`

The same recurrence, assembled from constructors:

```python
from flexssm.frontend import build, DiagonalGate, Outer, Inner

gla = build(
    transition=DiagonalGate("gk"),   # diag(exp(gk)) magnitude carry
    drive=Outer("k", "v"),           # the KV-write drive B_t
    readout=Inner("q"),              # the linear readout o_t = q · S_t
)
```

Here you name the pieces of the affine-in-state form directly: a `transition` (the carry `A_t`, built from generator nodes — `DiagonalGate`, `ScalarGate`, `RotationGate`, `Delta`, `DeltaR`), a `drive` (one or more `Outer` streams — the forcing term `B_t`), and a `readout` (`Inner` for the linear `q @ S`, or `Ridge` for the MesaNet solve). `build` defaults `drive` to a substrate `Outer()` and `readout` to `Inner("q")`, so the minimal call is just a transition.

`build(...)` returns the `Recurrence` IR directly. There is no function to trace — you have stated the structure outright.

## Both run the same way

Both doors give you a runnable. The traced door returns a `CompiledRecurrence` that you can call directly (it lazily traces, lowers, and runs the [faithfulness gate](./faithfulness-gate.md) on first call); the declarative door returns a `Recurrence`, whose `.compile()` produces the same `CompiledRecurrence`:

```python
import torch
q, k, v = torch.randn(2, 4, 256, 64), torch.randn(2, 4, 256, 64), torch.randn(2, 4, 256, 64)
gk = torch.nn.functional.logsigmoid(torch.randn(2, 4, 256, 64))

# traced door — call the decorated function
o, S = gla(q, k, v, chunk_size=64, gk=gk)

# declarative door — compile the IR, then call
o, S = gla.compile()(q, k, v, chunk_size=64, gk=gk)
```

There is also a single entry point that accepts *either* — pass it an authored function or a `build(...)` IR and it traces/lowers and gate-checks, returning the runnable:

```python
from flexssm.frontend import compile_recurrence

cr = compile_recurrence(gla)          # function OR Recurrence IR
o, S = cr(q, k, v, chunk_size=64, gk=gk)
```

A rejection from *either* door raises `RecurrenceError`; the traced door raises its `TraceError` subclass, the declarative door raises the base `RecurrenceError` from the IR's internal `_check`. Catch `RecurrenceError` to handle both.

## When to use which

The doors are symmetric, but they are not equally convenient for every job.

::: example Reach for the traced door when…
…you are authoring by hand and want the recurrence to *read as math*. Writing `decay(gk) * S + outer(k, v)` is the most direct statement of what the variant does, and the trace-time checker catches mistakes against the [theory](../concepts/admissibility.md) the moment you make them. This is the default surface, and the one the [Quickstart](../getting-started/quickstart.md) and [DSL Reference](./dsl-reference.md) are built around.
:::

::: example Reach for the declarative door when…
…you are composing variants *programmatically* — sweeping over generator choices, generating a family of configs, or building a recurrence whose pieces come from data rather than a literal function body. `build(transition=…, drive=…, readout=…)` lets you pass the parts as objects.
:::

There is one consequence of the difference worth knowing: the [faithfulness gate](./faithfulness-gate.md) needs a *literal authored function* to act as its oracle. A traced `@recurrence` has one, so its lowering is numerically cross-checked. An IR built directly through `build(...)` has no source function, so its `.compile()` takes the IR as authoritative and **skips** the numerical gate. If you want the numerical backstop, author through the traced door (or supply the literal function some other way).

## The same affine-in-state core

Whichever door you use, you end up describing the one canonical normal form:

$$
S_t = \underbrace{\mathrm{diag}(e^{g_t})\,R(\theta_t)}_{A_t}\, S_{t-1}
\;+\; \underbrace{\sum_a w_t^{(a)}\big(\alpha_t^{(a)\top} S_{t-1}\big)}_{\text{low-rank correction}}
\;+\; \underbrace{\sum_r (s_t\,k_t^{(r)})\, v_t^{(r)\top}}_{B_t\ (\text{drive})},
\qquad o_t = q_t^\top S_t .
$$

The traced door discovers this structure from the operations you wrote; the declarative door names it outright. Both then [normalize](../concepts/recurrence-model.md) to the canonical form — deriving the solver from structure, folding the scale, and validating the IR invariants — so a traced `gla` and a built `gla` are, downstream, the same object.

## Next steps

- **[DSL Reference](./dsl-reference.md)** — every op you can write inside `@recurrence`.
- **[Authoring Extras](./extras.md)** — biases, gated/normalized output, and MIMO drives, in both doors.
- **[The Faithfulness Gate](./faithfulness-gate.md)** — the numerical backstop behind the traced door.
- **[The Recurrence Model](../concepts/recurrence-model.md)** — the affine-in-state IR both doors target.
- **[The Variant Zoo](../variants/zoo.md)** — the supported models, each authorable through either door.
