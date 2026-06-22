---
title: Authoring Extras
description: Authoring the feature-engineering around the affine-in-state core — input biases, gated/normed/skip outputs, and MIMO drives — as configuration, not new generators.
---

# {{ $frontmatter.title }}

A real variant is more than its recurrence math. Production models wrap the affine-in-state core $S_t = A_t S_{t-1} + B_t,\; o_t = C_t S_t$ with **feature-engineering**: per-head input biases, a gated and normalized output, a `D·x` skip, MIMO up/down projections. FlexSSM calls these **extras** — coefficients attached at named *sites* around the recurrence — and you author them as part of the recurrence itself, so they flow all the way to the kernel spec with no kernel code.

::: aside Extras configure the core; they don't extend it
The carry $A_t$ is built only from the [admissible generators](../concepts/admissibility.md) — scalar, diagonal, rotation, low-rank. Extras do **not** add new generators of $A_t$. They are *configuration around* that core: a learned bias on the query, a sigmoid gate on the output, an extra drive stream. Each is a tensor bound at an existing site — a roster row — not a new piece of kernel machinery.
:::

## The mental model: sites

Everything that isn't a core generator attaches at one of a small set of **sites**:

| Site | When it runs | Example extra |
|---|---|---|
| `premap.q` | On the readout query, before the carry | `q_bias` — a learned input bias |
| `premap.k` | On the drive key, before the carry | `k_bias` |
| `premap.v` | On the drive value | a MIMO up-mixer |
| `out.transform` | On the readout output | a `z` gate, RMSNorm, a `D·x` skip, a MIMO down-mixer |

An extra is a **coefficient bound at a site**. Authoring an extra is declaring *which coefficient binds where, as what*; lowering turns that into the spec's operand roster (the tensors) and site bindings (the attachments).

## Typed coefficients first

Before a coefficient can be an operand, the system needs three facts the math doesn't reveal — its **kind** (`stream` per-token vs `const` per-head learned), **width** (symbolic over `{Dk, Dv, r, 1}`, where `r` is the MIMO rank), and **dtype**. Declare them in the signature as parameter defaults with [`stream`/`const`](./dsl-reference.md):

```python
from flexssm.frontend import recurrence, stream, const

@recurrence
def variant(S, q, k, v, *,
            gk=stream("Dk"),          # per-token, per-channel log-gate
            z=stream("Dv", "bf16"),   # output gate: per-token, width Dv, bf16
            q_bias=const("r*Dk"),     # per-head learned bias on q
            d_skip=const("1")):       # per-head D scalar for the skip
    ...
```

## Authoring extras — the traced door

In the traced door, extras are ordinary operations on the symbolic inputs.

### Input biases — just add

```python
q, k = q + q_bias, k + k_bias
```

`q + q_bias` is captured as a **premap bias**. The tracer records a binding at `premap.q` (the site comes from the input's role — `q` → `premap.q`, `k` → `premap.k`) carrying `q_bias`'s declared kind/width/dtype, and lowers the *base* `q` for the recurrence — the recurrence sees the un-biased input; the bias is a separate roster row. The bias commutes through feature maps and shifts (`l2norm(q) + q_bias`, `k.prev() + k_bias`), and a bias used at several sites is recorded once (deduplicated by `(coeff, site)`). Only a *coefficient* may be added to an input vector — `q + k` or `q + 1.0` raises a `TraceError`.

### Output transform — `output(...)`

```python
o = output(q @ S, gate=z, norm="rmsnorm", skip=d_skip)
```

`output(o, *, gate=None, norm=None, skip=None)` wraps the linear readout with the `out.transform` extras: a per-token `gate` (z-gated, optionally `norm="rmsnorm"` RMSNorm'd) and a per-head `D·x` `skip`. The operands take `gate`/`skip`'s declared kind/width/dtype — `z=stream("Dv","bf16")` becomes a `bf16` stream of width `Dv`, `d_skip=const("1")` a width-1 const.

## Authoring extras — the builder door

The [declarative door](./two-doors.md) takes the same extras as explicit nodes via `extras=`. The primitive is `Bind`; `Bias` and `Output` are ergonomic constructors over it.

### The primitive — `Bind`

```python
from flexssm.frontend import Bind

Bind(coeff, site=None, kind="stream", width="Dk", dtype="float32", expr="")
```

`Bind` is the flattened union of the spec's operand and site-binding. It has three shapes:

| Shape | Declares | Example |
|---|---|---|
| `Bind(c, site)` | an operand **and** a binding | `Bind("q_bias", "premap.q", "const", "r*Dk")` |
| `Bind(c, site=None)` | an operand only (no binding) | `Bind("mimo_z", kind="const", width="r*Dv")` |
| `Bind(coeff=None, site=…)` | a binding only (operand-less factor — a mask, a norm) | `Bind(None, "out.transform", expr="rmsnorm")` |

### Ergonomic constructors — `Bias` / `Output`

```python
from flexssm.frontend import build, Bias, Output, ScalarGate, RotationGate, Outer

build(
    transition=(ScalarGate("a"), RotationGate("theta")),
    drive=(Outer(), Outer(scale="beta", tap=-1)),
    extras=(
        *Bias(q="q_bias", k="k_bias"),                     # premap.q/k, per-head const r*Dk
        *Output(gate="z", norm="rmsnorm", skip="d_skip"),  # out.transform: z gate + D-skip
    ),
    name="mamba3",
)
```

`Bias(**inputs)` emits a `const("r*Dk")` bias at `premap.<input>` for each named input. `Output(gate=, norm=, skip=)` emits a `stream("Dv","bf16")` gate and/or a `const("1")` skip at `out.transform`. The builder door names coefficients as strings (kind/width/dtype live on the `Bind`); the traced door names them as typed parameters (kind/width/dtype live on the `stream`/`const` declaration). Same destination.

## MIMO drives

A MIMO variant carries **extra drive streams** beyond the substrate `k ⊗ v` — built from *captured arrays* rather than the positional `q`/`k`/`v`. In the builder door, an `Outer` with a non-`kv` source names its own key/value coefficients:

```python
from flexssm.frontend import build, DiagonalGate, Outer

build(
    transition=DiagonalGate("g"),
    drive=(Outer(), Outer("k2", "v2", source="mimo")),   # substrate + one MIMO stream
)
```

Each extra `tap=0` stream raises the carried-state coupling rank by one (the kernel's TMEM/pipeline budget tracks `state_rank` = 1 + extra MIMO streams + low-rank rank). A per-token scale on an extra MIMO stream is not supported (`scale·mimo`), and a low-rank correction combined with an extra drive is an unvalidated composition that raises (`lowrank+extra-drive`). The up/down projection *mixers* themselves are operands at `premap.v` / `out.transform` — `Bind`s, exactly like the biases above.

## Worked example — Mamba-3

Mamba-3 is the canonical extras-heavy variant: a scalar magnitude gate composed with a rotation, a two-tap drive, q/k input biases, and a z-gated RMSNorm output with a D-skip. The full authored recurrence, traced door:

```python
from flexssm.frontend import recurrence, stream, const, scalar, rotate, outer, output

@recurrence
def mamba3(S, q, k, v, *, a=stream("1"), theta=stream("Dk//2"), beta=stream("1"),
           z=stream("Dv", "bf16"), q_bias=const("r*Dk"), k_bias=const("r*Dk"), d_skip=const("1")):
    q, k = q + q_bias, k + k_bias                                              # premap.q/k biases
    S = rotate(theta) * (scalar(a) * S) + outer(k, v) + outer(beta * k.prev(), v.prev())  # 𝕊∘ℝot + 2-tap
    return S, output(q @ S, gate=z, norm="rmsnorm", skip=d_skip)              # out.transform
```

Everything here is *configuration around* the affine core. The carry `rotate(theta) * (scalar(a) * S)` is two core generators; the two `outer(...)` terms are the drive; the biases, gate, norm, and skip are extras — none of them generates a new $A_t$.

The recurrence is the complete specification: lowering reads the operand roster off the same authored math, with no per-variant switch. The structural fields come from the core (`gate_kind=SCALAR`, `rotation=True`, `conv_tap=True`), and the four extras become exactly four operand rows and four site bindings (`premap.q`/`premap.k`/`out.transform`×2), in canonical site order — *field-identical* to the hand-written Mamba-3 preset. That identity is the glue's central invariant, checked by authoring every preset and asserting the lowered config equals it.

## A note on roster order

Extras lower in a **canonical site order** (`premap.q < premap.k < premap.v < out.transform`, operand-only last), independent of the order you authored them in. This is exactly why `q + q_bias` (traced, where the readout is processed after the drive) and `Bias(q=...)` (builder) produce the *same* roster — and why the [two doors](./two-doors.md) stay equivalent down to the spec. Don't rely on authoring order; lowering sorts by site.

## `output(...)` vs an `output_mod`

`output(...)` declares the *kernel-fusable* output ops as roster bindings — it's structural. For an arbitrary **nonlinear** post-readout map, use an **`output_mod`** instead. The chunkwise form constrains only the *state update* (it must be affine); the readout is unconstrained, so an arbitrary per-token post-map — applied identically by the reference and the kernel, with no feedback into `S` — is admissible *by position* and faithful by construction:

```python
import torch.nn.functional as F
def rmsnorm(x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

@recurrence(output_mod=lambda o, *, v, z, d_skip, **_: rmsnorm(o + d_skip * v) * F.silu(z))
def gla_gated(S, q, k, v, *, gk, z=stream("Dv"), d_skip=const("1")):
    S = decay(gk) * S + outer(k, v)
    return S, q @ S                       # the readout; the mod transforms it per-token
```

The mod receives `(o, q=…, k=…, v=…, **coeffs)` (full `[B,H,L,·]` tensors) and returns the transformed `o`; the [faithfulness gate](./faithfulness-gate.md) synthesizes any coeffs it consumes and runs it on both references. `build(..., output_mod=…)` is the builder-door equivalent. The two are complementary: `output(...)` is the fusable declaration, `output_mod` is the general numerical transform.

## Next steps

- **[The Two Doors](./two-doors.md)** — the traced and declarative surfaces these extras attach to.
- **[DSL Reference](./dsl-reference.md)** — `stream`/`const`, `output`, and every other op.
- **[The Faithfulness Gate](./faithfulness-gate.md)** — how output mods and biases are numerically checked.
- **[The Variant Zoo](../variants/zoo.md)** — Mamba-3 and the rest, with their extras.
