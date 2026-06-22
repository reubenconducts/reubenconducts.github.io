---
title: FlexSSM
description: FlexAttention-style authoring for linear attention and state-space models.
---

# {{ $frontmatter.title }}

**FlexSSM** brings [FlexAttention](/posts/flex-bwd)-style authoring to **linear attention and state-space models (SSMs)**.

It rests on a single observation: these variants look different on paper but share the *same* **chunkwise kernel backbone**. FlexSSM exposes that backbone as a dead-simple authoring surface — you write the recurrence as ordinary math on a state, and it compiles to a performant kernel (a validated PyTorch reference anywhere, or a fused Blackwell kernel).

::: aside The idea
GLA, DeltaNet, GDN, KDA, Mamba‑2, Mamba‑3 — different recurrences, one shared chunkwise backbone. Expose the backbone once, and authoring a new variant becomes a few lines of math instead of a new kernel.
:::

## Author a recurrence

Here is Gated Linear Attention — written **both ways**. The two doors produce the *identical* recurrence and compile to the same kernel:

::: code-group

```python [Traced — @recurrence]
from flexssm.frontend import recurrence, decay, outer

@recurrence
def gla(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)   # gated carry + KV-write drive
    return S, q @ S                   # linear readout

o, S = gla(q, k, v, chunk_size=64, gk=gk)
```

```python [Declarative — build()]
from flexssm.frontend import build, DiagonalGate, Outer, Inner

gla = build(transition=DiagonalGate("gk"), drive=Outer("k", "v"), readout=Inner("q"))

o, S = gla.compile()(q, k, v, chunk_size=64, gk=gk)
```

:::

The **traced** door lets you write *one timestep* as math on a symbolic state `S` — exactly the way FlexAttention lets you write a `score_mod`. The **declarative** door assembles the same recurrence from named parts. Either way, FlexSSM reads off a canonical intermediate representation and proves it admissible — or rejects it with a theory-grounded reason.

## How it works

Every authored recurrence becomes one canonical **affine-in-state** IR — $S_t = A_t S_{t-1} + B_t$, $\;o_t = C_t S_t$ — and from there flows down two parallel paths that are kept honest by a numerical gate:

```text
                 author a recurrence
              ┌──────────┴───────────┐
          @recurrence              build(...)          two authoring doors
              └──────────┬───────────┘
                   Recurrence IR                       Sₜ = Aₜ·Sₜ₋₁ + Bₜ ,  oₜ = Cₜ·Sₜ
              ┌──────────┴───────────┐
        engine.lower            frontend.lower
              │                       │
         SSMConfig            reference primitives
              │                       │
        SSMKernelSpec         ChunkwiseSSMSkeleton     PyTorch oracle (any device)
   (= config × schedule           │
        × problem)                 │
              │        faithfulness gate ◄─────────────┘   authored math ≟ lowering
          compile
              │
      SM100 kernel    one const_expr-specialized Blackwell kernel
```

The transition $A_t$ is built from a small, closed set of **generators** — scalar, diagonal, rotation, and low-rank — each chosen because it has a cheap, matmul-rich chunkwise form. Composing them spans most of the linear-attention literature.

## Where to start

- **[Installation](./getting-started/installation.md)** — set up FlexSSM and check your hardware.
- **[Quickstart](./getting-started/quickstart.md)** — author and run your first recurrence in five lines.
- **[The Recurrence Model](./concepts/recurrence-model.md)** — the affine-in-state IR and the four generators.
- **[The Two Doors](./authoring/two-doors.md)** — traced `@recurrence` vs. declarative `build()`.
- **[The Variant Zoo](./variants/zoo.md)** — every supported model and its status.

## Status

The PyTorch reference is validated end-to-end at machine precision. On Blackwell (SM100), the **diagonal family** (linear attention, RetNet, GLA, Mamba‑2/SSD) and the **delta family** (DeltaNet, GDN, KDA, RWKV‑7) run the fused kernel and are green against fp64 oracles. Several further variants (Mamba‑3, MesaNet, rank‑$r$ delta, MIMO) are authored and lower to specs, with kernel bodies in progress — see the [Variant Zoo](./variants/zoo.md) for the live status table.
