---
title: DSL Reference
description: Every operation you can write inside a @recurrence body — carries, drives, corrections, feature maps, readouts, and the inadmissible boundary.
---

# {{ $frontmatter.title }}

This is the vocabulary of the [traced door](./two-doors.md). Inside a `@recurrence` body you manipulate a symbolic state `S` (a typed `LinearState`) and the per-token input vectors `q`, `k`, `v` (typed `InputVec`s), composing the operations below. The tracer reads the structure off the operations you compose; an operation outside the [admissible class](../concepts/admissibility.md) raises a `TraceError`, which *is* the "no cheap chunkwise form" verdict.

Import the ops from the package root:

```python
from flexssm.frontend import (
    recurrence, decay, scalar, rotate,    # carries
    outer,                                # drive / low-rank correction
    elu_p1, l2norm,                       # feature maps
    stream, const,                        # coefficient declarations
    output,                               # output transform
    dense, banded,                        # the inadmissible boundary (raise)
)
```

::: aside The body is one timestep
A `@recurrence` function describes a *single* step: how the entering state `S` becomes the updated state, and what the readout reads. The signature is fixed — it must begin `(S, q, k, v, *, <coeffs>)` and `return S_new, o`. Everything below is what you may write between those two lines.
:::

## Carries — left-multiply the state ($A_t$)

A carry transforms the entering state. You may compose **at most one magnitude gate and one rotation** per step; two carries of the same family raise (`multi-carry`) — compose the gates yourself (e.g. `decay(g1 + g2)`).

| Op | Signature | Semantics |
|---|---|---|
| `decay` | `decay(g) * S` | Per-channel magnitude carry $\mathrm{diag}(e^{g})$ — `g` is a **log-domain** gate (𝔻). |
| `scalar` | `scalar(a) * S` | Shared-across-channels scalar carry $a\,I$ (𝕊). |
| `rotate` | `rotate(theta) * S` | Frame rotation $R(\theta)$ — data-dependent RoPE (ℝot). |

```python
S = decay(gk) * S + outer(k, v)              # diagonal magnitude decay (GLA)
S = rotate(theta) * (scalar(a) * S) + outer(k, v)   # scalar magnitude ∘ rotation (Mamba-3 carry)
```

The carry must act on the **entering** state only. Wrapping a *drive* in a carry — `decay(g) * (S + outer(k, v))` — would decay-scale the drive, which the chunkwise skeleton does not realize; it raises (`carry∘(S+drive)`). Write the carry on the state: `decay(g) * S + outer(k, v)`.

A carry coefficient must be a per-token tensor, not a Python constant: a numeric carry raises (`{kind}(const)`) — pass a (constant) tensor instead.

## Drive and correction — `outer(...)`

`outer(a, b)` is the single most overloaded op, and its meaning is set by its operands.

::: definition outer(a, b)
The outer product $a \otimes b$. With **two input vectors** it is a **drive** summand — a KV-write into $B_t$. With **one operand a state-contraction** `α @ S`, it is a **low-rank correction** $w \otimes (\alpha^\top S)$ (𝕃_r) — the delta-rule erase/write term.
:::

### Drive (KV-write)

```python
S = decay(gk) * S + outer(k, v)              # the substrate KV-write
```

`outer(k, v)` with the substrate `k` and `v` is the rank-1 drive $B_t = k_t v_t^\top$. You can scale one side by a per-token width-1 gate (`outer(beta * k.prev(), v.prev())` — see [`.prev()`](#conv-tap)) and you can add **extra** streams using captured arrays rather than the substrate (MIMO — see [Authoring Extras](./extras.md)). A drive scaled on **both** sides raises (`double-scale`); a *negated* drive `S - outer(k, v)` raises (`-outer(k,v)`) — fold the sign into a coefficient.

### Low-rank correction (delta rule)

When one operand of `outer` is a state-contraction `α @ S`, the term is a delta-rule correction:

```python
S = S - outer(k, k @ S) + outer(k, v)        # DeltaNet: erase along k, then write v
```

The contraction `α @ S` must read the **entering** state $S$, not a transformed one. Contracting a carried state — `outer(w, α @ (decay(g) * S))` — is the *compositional* $D\circ(I + w\alpha^\top)$ form (GatedDeltaNet/KDA-style), a different recurrence the additive-DPLR skeleton does not realize; it raises (`outer(w, α@(carry·S))`). Several corrections in one step fold into a single rank-$r$ node.

## Feature maps — `elu_p1` / `l2norm`

A feature map is an elementwise $\varphi$ applied to `q` and/or `k` *before* the recurrence. It is a pre-map; it does **not** change the transition structure.

| Op | Semantics |
|---|---|
| `elu_p1(x)` | $\mathrm{ELU}(x) + 1$ — the Based / linear-attention positivity map. |
| `l2norm(x)` | $x / \lVert x \rVert_2$ — L2 normalization (the GDN/KDA key normalization). |

```python
q, k = elu_p1(q), elu_p1(k)                  # Based feature map on both sides
S = l2norm(k) @ S                            # ... applied to the delta erase key (folds into fmap_k)
```

Only **one** feature map is supported, on `q`/`k` only. Two *different* maps on q vs k raise (`φq≠φk`); a map on the drive value `v` raises (`φ(v)`); a map on a low-rank erase key other than `k` raises (`φ(α)`).

## Coefficient declarations — `stream` / `const`

Coefficients (gates, angles, biases) enter through the function signature as parameter **defaults** that declare their kind, width, and dtype — facts the math alone doesn't reveal.

| Op | Signature | Semantics |
|---|---|---|
| `stream` | `stream(width="Dk", dtype="float32")` | A **per-token** coefficient (loaded every chunk; gets a pipe) — a gate `g=stream("Dk")`, an angle `theta=stream("Dk//2")`. |
| `const` | `const(width="Dk", dtype="float32")` | A **per-head learned** coefficient (loaded once per `(b,h)` tile) — a bias `q_bias=const("r*Dk")`, a skip `d_skip=const("1")`. |

```python
@recurrence
def gla(S, q, k, v, *, gk=stream("Dk")):     # a per-token, per-channel log-gate
    ...
```

Bare parameters still work via a name heuristic (`gamma`/`beta_tap`/`lamb` → width 1, else `Dk`), but the moment a coefficient becomes an *operand*, declare it — that's what makes its roster row exact. See [Authoring Extras](./extras.md) §2.

## Readout — `q @ S` and the ridge solve ($C_t$)

The readout produces $o_t$ from the **post-update** state. The state update must be affine; the readout is unconstrained.

| Op | Semantics |
|---|---|
| `q @ S` | The linear (inner-product) readout $o_t = q_t^\top S_t$ — the universal substrate readout. |
| `S.ridge_readout(q, lamb)` | The ridge / MesaNet readout $o_t = \big((h_{kk} + \lambda I)^{-1} q_t\big)^\top h_{kv}$ — inverts the running key-Gram. |

```python
return S, q @ S                              # linear readout
```

The contraction in `q @ S` must read the state returned as the first value — reading a stale or entering state raises (`readout(non-final S)`). Writing `S @ x` is not a readout and raises; write `q @ S`. The ridge readout requires a positive-definite-preserving carry, so it does **not** compose with a rotation or a low-rank correction (`ridge+nonPSD-carry`); see [Composability](../concepts/composability.md).

## Output transform — `output(o, gate=, norm=, skip=)`

`output(...)` wraps the linear readout with kernel-fusable post-readout ops, declared as roster bindings.

::: definition output(o, *, gate=None, norm=None, skip=None)
Wrap the linear readout `o = q @ S` with an optional per-token `gate` (z-gated, optionally `norm="rmsnorm"` RMSNorm'd) and a per-head `D·x` `skip`. The `gate`/`skip` operands take their declared `stream`/`const` kind/width/dtype as the roster row.
:::

```python
return S, output(q @ S, gate=z, norm="rmsnorm", skip=d_skip)
```

`output(...)` is the *fusable declaration* (the epilogue's roster); for an arbitrary nonlinear post-map use an **`output_mod`** instead (admissible by position — see [Authoring Extras](./extras.md) §"output mods").

## Conv tap — `.prev()` {#conv-tap}

`x.prev()` (equivalently `x.prev(1)`) is the one-token-shifted ("trapezoidal" / conv halo) tap on an input vector — the previous token's value. It pairs with the substrate drive to make a two-tap drive.

```python
S = scalar(a) * S + outer(k, v) + outer(beta * k.prev(), v.prev())   # 2-tap drive
```

Only a **one-step** lookback is representable; `.prev(n)` with `n > 1` is not supported in the eager oracle.

## The inadmissible boundary — `dense` / `banded`

These name a data-dependent matrix coefficient. Multiplying the state by one is **exactly the boundary** of the cheaply-chunkable family — `@ S` always raises.

| Op | What it names | `@ S` |
|---|---|---|
| `dense(name)` | A generic data-dependent $d \times d$ transition. | Raises: full semiseparable rank, no cheap generator — $O(d^3)$ composition. |
| `banded(name)` | A band-structured data-dependent transition. | Raises: a non-trivial band grows under repeated products → unbounded representation. |

```python
S = dense("W") @ S + outer(k, v)             # raises TraceError: dense data-dependent transition
```

These are intentional, theory-grounded rejections, not bugs: a parallel chunkwise form *exists* for these, but it is outside the cheap, matmul-rich class the frontend targets ([theory §6](../theory/characterization.md)). They mark where the admissible class ends. See [Admissibility](../concepts/admissibility.md) for the full picture of what raises and why.

## Next steps

- **[The Two Doors](./two-doors.md)** — the same vocabulary, plus the declarative `build(...)` alternative.
- **[Authoring Extras](./extras.md)** — biases, gated/normalized output, and MIMO drives.
- **[Admissibility](../concepts/admissibility.md)** — the theory behind every rejection above.
- **[The Faithfulness Gate](./faithfulness-gate.md)** — the numerical net under the structural checks.
- **[The Variant Zoo](../variants/zoo.md)** — these ops assembled into every supported model.
