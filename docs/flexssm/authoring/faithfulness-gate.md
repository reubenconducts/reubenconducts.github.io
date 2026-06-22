---
title: The Faithfulness Gate
description: The eager interpreter runs your authored function as an independent oracle and checks the chunkwise lowering against it — the numerical backstop behind every structural rejection.
---

# {{ $frontmatter.title }}

The [structural checker](./dsl-reference.md) rejects authored recurrences that step outside the [admissible class](../concepts/admissibility.md) — but it only knows about the cases it enumerates. The **faithfulness gate** is the generic numerical net beneath it: it runs your literal authored function as an *independent oracle* and compares it, on random inputs, against the chunkwise lowering the kernel actually uses. If they disagree, it raises rather than returning a wrong answer.

::: aside The authored function is its own oracle
The same `@recurrence` function that *traces* to the IR can also be *executed literally*, one timestep at a time, on real tensors — without ever going through the IR or the chunkwise lowering. That literal execution is a ground truth for what you wrote, derived from the function itself. So every authored recurrence carries its own oracle: there is no per-variant reference code to write or to get wrong.
:::

## Two executions of one function

The DSL ops in `symbols.py` are dual-mode. When the tracer runs your function on *symbolic* objects, `decay(g) * S`, `outer(k, v)`, and `q @ S` record structure. When the eager interpreter runs the same function on *concrete* tensors, those same ops dispatch (via an internal `_eager` marker) to real torch math — a scalar carry becomes `S * exp(g)`, a rotation becomes a row-pair rotation, `outer` becomes an einsum, `q @ S` a contraction. Your function body never changes; only what flows through it does.

The eager path runs the recurrence **sequentially** over the sequence — `for t in range(L)`, one step at a time, exactly as written:

```python
from flexssm.frontend.eager import eager_run

# fn(S, q, k, v, **coeffs) applied one timestep at a time → (o, S_final)
ref_o, ref_S = eager_run(fn, q, k, v, coeffs)
```

This is deliberately *not* the chunkwise form. It is the naive, literal recurrence — the definition you wrote — computed step by step. That makes it an independent oracle: it shares no code with the chunk-parallel lowering it is meant to check.

## `verify_faithful` — the gate

`verify_faithful` is the compile-time gate. It traces and lowers the recurrence, then on random inputs runs the literal sequential recurrence against the chunkwise skeleton **across several chunk sizes** and raises `FaithfulnessError` on any disagreement:

```python
from flexssm.frontend.eager import verify_faithful

verify_faithful(fn, B=2, H=2, L=24, Dk=8, Dv=12,
                seeds=(0, 1, 2), chunks=(1, 4, 8, 24), tol=1e-12)
```

The procedure, per seed:

1. **Synthesize valid random inputs** — `random_inputs` reads the IR's coefficient specs and generates each operand in its correct role and width: gates as `logsigmoid` samples, angles scaled small, erase/write keys small, biases small, scales through a sigmoid. A `diagonal ∘ rotation` carry gets a pair-constant magnitude (otherwise even the literal recurrence's complex-SSM interpretation is ill-posed).
2. **Run the literal recurrence** sequentially (`eager_run`) — the oracle — then apply any [`output_mod`](./extras.md).
3. **Run the chunkwise lowering** (`ChunkwiseSSMSkeleton`) for **every** chunk size in `chunks` that divides `L`, applying the same output transform.
4. **Compare** — the worst absolute difference over readout and final state. If it exceeds `tol`, raise `FaithfulnessError`.

The inputs are **fp64** (`torch.float64`). The check runs at machine precision, so a mismatch means a genuine structural disagreement, not floating-point noise. Sweeping chunk sizes (including `chunk=1`, the degenerate sequential case, and `chunk=L`, the whole sequence) catches lowerings that are right for one tiling and wrong for another.

::: theorem Admission implies correctness
The gate is the numerical backstop behind the structural rejections. The structural checker rejects the *enumerated* inadmissible forms; the gate catches **anything else** — any composition or operand modifier that slips past the checker but that the chunkwise lowering does not faithfully reproduce. A recurrence is admitted only if its lowering numerically reproduces the literal authored recurrence. So *admission ⇒ correctness*: you can never get a silently-wrong answer from an unfaithfully-lowered recurrence — it is rejected first.
:::

## When the gate runs

The gate runs automatically on the first compile of a traced recurrence — by default on the first call:

```python
o, S = gla(q, k, v, chunk_size=64, gk=gk)   # first call: trace → lower → verify_faithful → run
```

`compile(check=True)` is the default; pass `check=False` as an escape hatch to bypass it.

Two situations skip the gate, both because there is nothing to check it *with*:

- **IR-sourced compiles.** A recurrence built directly through [`build(...)`](./two-doors.md) has no literal source function, so there is no oracle. The IR is taken as authoritative and the gate is skipped. (Author through the traced door if you want the numerical backstop.)
- **The ridge / MesaNet readout.** A `RIDGE` readout is excluded from the eager check — the eager interpreter does not implement the ridge solve (`eager ridge readout (MesaNet) not supported`), so a `verify_faithful` on a ridge recurrence returns without running. MesaNet sits on the frontier; its correctness rests on the structural [composability](../concepts/composability.md) constraints rather than this gate.

## Why it closes the loop

Without the gate, the only reference for a chunkwise lowering would be code *derived from the same IR* the lowering came from — a circular self-validation. The eager interpreter breaks that circle: it runs the **author's literal function**, not the IR. So the chain of trust is end-to-end —

- the author writes a recurrence;
- the structural checker proves it admissible (or rejects it with a theory-grounded reason);
- the eager interpreter executes that *same authored function* sequentially as an independent oracle;
- the gate proves the chunkwise lowering reproduces the oracle at fp64, across chunk sizes;
- and only then does it run.

— with zero per-variant oracle code. The authored function is its own oracle, and the gate is what makes that guarantee numerical rather than merely structural.

## Next steps

- **[Admissibility](../concepts/admissibility.md)** — the structural rejections the gate backs up.
- **[The Two Doors](./two-doors.md)** — why the traced door gets the gate and the builder door doesn't.
- **[Authoring Extras](./extras.md)** — how output mods and biases are synthesized and checked.
- **[The Reference](../architecture/the-reference.md)** — the validated chunkwise reference the gate checks against.
- **[Composability](../concepts/composability.md)** — the constraints behind the MesaNet exclusion.
