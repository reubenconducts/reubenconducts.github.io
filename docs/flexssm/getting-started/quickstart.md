---
title: Quickstart
description: Author, inspect, and run your first FlexSSM recurrence in five lines.
---

# {{ $frontmatter.title }}

This page takes you from nothing to a running linear-attention variant in a few lines. We'll author **Gated Linear Attention (GLA)**, inspect how FlexSSM classifies it, run it on the reference backend, and then on the fused Blackwell kernel. If you haven't set up the package yet, start with [Installation](./installation.md).

## 1. Author the recurrence

You describe **one timestep** of the recurrence as ordinary math on a symbolic state `S`:

```python
from flexssm.frontend import recurrence, decay, outer

@recurrence
def gla(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)   # gated carry + KV-write drive
    return S, q @ S                   # linear readout

```

`decay(gk)` is a per-channel gate $\mathrm{diag}(e^{g_k})$, `outer(k, v)` is the key–value write, and `q @ S` contracts the query against the updated state. The decorator traces this function once and reads off the IR. Tracing runs your function on *symbolic* inputs, not tensors — nothing numeric happens yet; FlexSSM is just watching which operations you compose.

::: definition Affine-in-state
A recurrence is **admissible** when its state update is *affine in the state* — linear in $S_{t-1}$ plus a state-independent drive:
$$S_t = A_t\, S_{t-1} + B_t, \qquad o_t = C_t\, S_t.$$
The readout $C_t$ may be nonlinear; the **update** may not. This is exactly the condition that guarantees an efficient chunkwise form.
:::

## 2. Inspect the verdict

Before running anything, ask FlexSSM what it made of your recurrence:

```python
print(gla.verdict)
```

```text
# (illustrative)
✓ gla — admissible
  generators : Diagonal
  drive      : rank-1 (kv)
  readout    : linear
  solver     : none
  state_rank : 1
  kernel     : pure-GEMM (diagonal family, no chunk solve)
```

This classification is **free** — it's pure Python and pulls in no GPU or PyTorch. It tells you which kernel class your variant lowers to before you spend a second compiling. And if your recurrence were *not* admissible, the verdict would instead carry the rejection reason, the offending operation, and a pointer into the theory — never a silent failure.

## 3. Run it (the reference backend)

Calling the compiled recurrence runs the **validated PyTorch reference** — it works on any device, CPU included, and is the same code path the faithfulness gate checks against:

```python
import torch

B, H, L, Dk, Dv = 2, 4, 256, 64, 64
q, k, v = (torch.randn(B, H, L, Dk),
           torch.randn(B, H, L, Dk),
           torch.randn(B, H, L, Dv))
gk = torch.nn.functional.logsigmoid(torch.randn(B, H, L, Dk))   # log-domain gate

o, S = gla(q, k, v, chunk_size=64, gk=gk)
```

The readout you get back is $o_t = q_t^\top S_t$ at every position, computed chunk-parallel and bit-faithful to the naive sequential recurrence. The first call also runs the **faithfulness gate** — your literal function vs. the chunkwise lowering on random fp64 inputs — so a mismatch raises rather than returning a wrong answer.

## 4. Run the fused kernel (Blackwell)

On an SM100 (Blackwell) GPU, the *same* recurrence runs the fused kernel through the `prefill` verb:

```python
from flexssm.engine.verbs import prefill

o, S = prefill(gla, q.cuda(), k.cuda(), v.cuda(), gk=gk.cuda())
# shorthand: gla.prefill(q, k, v, gk=gk)
```

Nothing about your recurrence changed — only the backend. The engine lowers `gla` to an `SSMConfig`, composes it with a schedule and the problem shape into an `SSMKernelSpec`, and compiles a cached, tvm-ffi runner. See [The Pipeline](../architecture/pipeline.md) for the full journey.

## 5. The other door

Everything above used the **traced** door (`@recurrence`). The same recurrence can be assembled **declaratively** from builder constructors — useful when you're composing variants programmatically:

```python
from flexssm.frontend import build, DiagonalGate, Outer, Inner

gla = build(transition=DiagonalGate("gk"), drive=Outer("k", "v"), readout=Inner("q"))
o, S = gla.compile()(q, k, v, chunk_size=64, gk=gk)
```

Both doors produce the **same IR** and the same kernel. Which you reach for is a matter of taste — see [The Two Doors](../authoring/two-doors.md).

## Next steps

- **[The Recurrence Model](../concepts/recurrence-model.md)** — what $A_t$, $B_t$, $C_t$ can be, and the four generators.
- **[DSL Reference](../authoring/dsl-reference.md)** — every op you can write inside `@recurrence`.
- **[Authoring Extras](../authoring/extras.md)** — biases, gated/normalized output, MIMO drives.
- **[The Variant Zoo](../variants/zoo.md)** — turn `gla` into GDN, KDA, or Mamba‑3 by changing a line.
