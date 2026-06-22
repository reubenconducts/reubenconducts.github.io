---
title: The Pipeline
description: From an authored recurrence to a running kernel — the two parallel lowerings and the two gates that keep them honest.
---

# {{ $frontmatter.title }}

You write a recurrence as math on a state ([the two doors](../authoring/two-doors.md)). What happens between that function and a fused Blackwell kernel is a short, total pipeline — and a *second* pipeline running alongside it, producing a PyTorch oracle that the kernel is checked against. This page walks both, end to end.

The whole story is one observation made operational: linear-attention and SSM variants share a common **chunkwise kernel backbone**, so authoring reduces to a tiny surface that *lowers* — twice, in parallel — onto that backbone. The payoff is the FlexSSM thesis: one shared kernel backbone makes authoring dead-simple, and the simplicity costs nothing at runtime because each lowering bakes a concrete, fully specialized kernel.

## The map

```text
                          author a recurrence
                     ┌──────────────┴──────────────┐
                 @recurrence                    build(...)             two front doors
                     └──────────────┬──────────────┘
                               Recurrence IR              Sₜ = Aₜ·Sₜ₋₁ + Bₜ ,  oₜ = Cₜ·Sₜ
                     ┌──────────────┴──────────────┐
            engine.lower.lower            frontend.lower.lower_to_primitives
       (Recurrence → SSMConfig)        (Recurrence → [StructuralPrimitive] + packer)
                     │                              │
                 SSMConfig                  [StructuralPrimitive]
                     │  × Schedule × Problem        │
       lower_to_spec │  (default_schedule)          │
                     ▼                              ▼
              SSMKernelSpec                ChunkwiseSSMSkeleton          PyTorch oracle (any device, CPU ok)
       (= config × schedule × problem)             │
                     │                              │
            engine.bind.Binding          ◄─ faithfulness gate (frontend) ─►   authored fn ≟ chunkwise lowering
        (Problem + runtime facts)                  │                          verify_faithful, fp64
                     │                              │
       engine.compile.prefill_runner               │
         (cute.compile, tvm-ffi)                    │
                     │                              │
              PrefillRunner ◄──── oracle gate (engine) ───┘   compiled kernel ≟ fp64 reference
                     │                                        verify.oracle_check, first compile
        FlexSSMPrefillForwardSm100                 the one SM100 prefill kernel
```

The left rail is the **kernel rail**; the right rail is the **reference rail**. Both descend from the same `Recurrence` IR. Two gates tie them together: the *faithfulness gate* on the frontend (does the chunkwise reference match the literal authored math?) and the *oracle gate* in the engine (does the compiled kernel match the fp64 reference?). Neither rail trusts the other — they are independent lowerings that must agree.

::: aside The torch-free boundary
The package *roots* import without PyTorch. `flexssm.frontend`, `engine.lower`, `engine.schedule`, and `kernels.config` are all pure Python — you can author a recurrence, lower it to an `SSMConfig`, compose a full `SSMKernelSpec`, and read its verdict on a laptop with no GPU and no torch installed. Torch is pulled in *lazily*, only when `bind` / `compile` / `verify` are actually invoked (`engine.bind.Binding.from_tensors` reads `torch.cuda` device properties; `engine.compile` runs `cute.compile`; `engine.verify` builds fp64 tensors). Classification is free; compilation is where the cost lives.
:::

## The shared trunk: the Recurrence IR

Both front doors — the traced `@recurrence` decorator and the declarative `build(...)` — produce the *same* normalized intermediate representation: a `Recurrence` whose update is **affine in the state**,

$$S_t = A_t\, S_{t-1} + B_t, \qquad o_t = C_t\, S_t.$$

This is the root of the tree. Everything below is a lowering of this one object. The readout $C_t$ may be nonlinear; the *update* may not — that is exactly the condition that admits a recurrence into the IR. See [The Recurrence Model](../concepts/recurrence-model.md) for what $A_t$, $B_t$, $C_t$ can be, and [Admissibility](../concepts/admissibility.md) for the gate at trace time.

## The kernel rail (left)

### 1. Lower to an `SSMConfig`

`engine.lower.lower(rec)` rebinds the normalized IR to an `SSMConfig` — the **mathematics axis** of the kernel spec.

::: aside Lowering is a rebinding, not a translation
The function header says it outright: *"each admissible generator maps to a knob, total over the IR the frontend admits."* Both objects are normal forms of the same generator algebra, so lowering copies structure across rather than re-deriving it. A `Scalar` carry becomes `gate_kind=SCALAR`; a `Diagonal` carry becomes `gate_kind=DIAGONAL`; a `Rotation` carry sets `rotation=True`; a low-rank correction becomes `solve_kind=TRIANGULAR` with `lowrank_rank=r`; the drive's streams and taps become `mimo_rank` / `conv_tap`; feature map, readout, and scale pass through verbatim; authored `Bind`s become `extra_operands` / `extra_bindings`. There is exactly one rejection: a multi-step (DeltaProduct) correction (`t.lowrank.n_steps > 1`) has no `SSMConfig` knob and raises `RecurrenceError` with its theory anchor — it runs on the reference rail only.
:::

**Inputs:** a normalized `Recurrence` (`rec.normalize()`), optional `name`. **Output:** an `SSMConfig` — frozen, pure Python, no torch. Whether the kernel has *bodies* for the lowered config is a later, separate fact (`SSMKernelSpec.implementability()`, not decided here).

### 2. Compose the full spec

The math axis alone does not pin a kernel. `engine.lower.lower_to_spec` composes it with two more axes:

$$\textsf{SSMKernelSpec} \;=\; \textsf{SSMConfig} \,\times\, \textsf{Schedule} \,\times\, \textsf{Problem}.$$

The `Schedule` (residency, dtypes, register splits) defaults from the variant's *structure* via `default_schedule(cfg)` — the delta family (`solve_kind=TRIANGULAR`) gets `state_in_tmem=True`; everything else gets the bare `Schedule()`. The `Problem` (shapes, varlen, GQA) defaults or is read off the tensors at the call site. The product is one frozen value, and it is the only thing the kernel planners ever consume. See [The Kernel Spec](./the-spec.md) for the three axes and every field.

### 3. Bind tensor conventions

`engine.bind` is the one room where layout conventions live (token-major packing, gate domains, state value-major layout). `Binding.from_tensors(spec, q, v, ...)` produces a `Binding` — the `Problem` axis plus constructor-bound runtime facts: head counts `h_q` / `h_v`, the `use_initial_state` / `store_final_state` / `enable_checkpoints` flags, `num_sm`, `device_index`, and the `sm_arch` string (the compiled artifact differs by arch). The pair `(spec, binding)` *is* the compile-cache key: same spec + same binding ⇒ same compiled artifact.

### 4. Compile to a cached runner

`engine.compile.prefill_runner(spec, binding)` first checks `spec.implementability()` and the dataflow planner *before* touching the cache machinery, so an unsupported variant raises `NotImplementedError` with a clear reason (`f"{spec.name}: {why}"`) rather than failing deep in a lock. It then runs `cute.compile` over **fake tensors** (zero-memory cute stand-ins carrying only layouts, dtypes, alignment, and dynamic-mode marks) and returns a `PrefillRunner` — a callable that dispatches torch tensors straight to the kernel through tvm-ffi. Compiles are cached in memory and on disk and shared across processes (the cache dir is fingerprinted over the sources, so stale artifacts self-invalidate). The runner dispatches to the one implemented device kernel, `FlexSSMPrefillForwardSm100`. See [The Engine](./the-engine.md) for the compile/cache machinery and the verbs.

The mapping of the spec onto the device — the warp-specialized phase schedule that *is* the chunkwise backbone — is the kernel's job. See [The Phase Spine](../kernel/phase-spine.md).

## The reference rail (right)

In parallel, `frontend.lower.lower_to_primitives(rec)` lowers the same IR to a tuple `([StructuralPrimitive], packer)` — the validated list of primitives plus a coefficient packer. Those primitives are handed to a `ChunkwiseSSMSkeleton([...primitives...], chunk_size, scale)` — a pure-PyTorch realization of the same phase-ordered chunkwise backbone, runnable on any device including CPU. A variant, on this rail, is *a list of primitives*; the skeleton owns the irreducible $q\!\cdot\!k^\top\!\cdot\!v$ substrate (the load / score / solve / state / out phases) and calls each primitive's phase hooks in order. `StructuralPrimitive` is not an ABC — its hooks default to no-ops, so primitives compose simply by the skeleton invoking every hook in phase order. This is the **oracle**: the validated ground truth the kernel is measured against. See [The Reference Backend](./the-reference.md).

## The two gates

The pipeline produces three artifacts that must all describe the *same* function — the literal authored math, the chunkwise reference, and the compiled kernel. Two numerical gates enforce that, one per rail.

::: theorem The faithfulness gate (frontend)
`verify_faithful` (in `frontend/eager.py`) runs the literal authored function — the sequential interpreter — against the chunkwise skeleton lowering on random fp64 inputs across several chunk counts (`chunks=(1, 4, 8, 24)`) at a tight tolerance (`tol=1e-12`). A mismatch raises. It runs on the first `.compile()` of a traced `@recurrence` (an IR-sourced compile has no literal function, so it is skipped and says so). This ties the *authored math* to its *chunkwise lowering* — the reference rail is faithful to what you wrote.
:::

::: theorem The oracle gate (engine)
On the first compile of every spec, `verify.oracle_check(spec)` synthesizes inputs from the spec's knobs, runs the compiled kernel at a small shape, and compares against the fp64 math reference — `backward.reference.fwd_diag` for the diagonal family, the sequential delta oracle `fwd_delta` for the delta family (and `fwd_trap` for the trapezoidal tap). A mismatch *refuses to run* rather than returning a wrong answer; a spec with no wired oracle returns `(None, detail)` and runs ungated, but says so. This ties the *compiled kernel* to the *fp64 reference*.
:::

The two rails meet at the IR and meet again at these gates. Because both lowerings descend from the same `Recurrence`, they must also agree on **derived facts** that budget the kernel — the clearest example being `state_rank`. The number has three independent definitions: the frontend IR (`ir.state_rank(rec)`), the math axis (`SSMConfig.state_rank`), and the reference skeleton (`ChunkwiseSSMSkeleton.state_rank()`, summing each primitive's `state_rank_delta()`). `engine.lower.lower` asserts the `SSMConfig` value equals the IR value:

```python
assert cfg.state_rank == ir.state_rank(rec), (
    f"{cfg.name}: spec state_rank {cfg.state_rank} != IR state_rank {ir.state_rank(rec)}"
)
```

The layers are kept in agreement by **assertion** — three vantage points on the same number, cross-checked — not by importing one definition into the others. See [The Kernel Spec](./the-spec.md#state-rank-has-one-home) for where that number is defined and [The Faithfulness Gate](../authoring/faithfulness-gate.md) for the full faithfulness story.

## What runs today

The verbs `prefill` and `verify` work end to end. `backward` and `decode` are reserved: their surfaces are wired and raise `NotImplementedError` with the coverage story. Training today differentiates *through the recurrence* (the authored function is differentiable end to end), not through the kernel — the certified-adjoint kernel replay has not landed yet. See [The Engine](./the-engine.md#the-verbs) for the verb table.

## Where to go next

- **[The Kernel Spec](./the-spec.md)** — the three axes, the closed vocabularies, the derived properties, and the implementability gates.
- **[The Engine](./the-engine.md)** — lowering, binding, compilation, caching, and the verbs.
- **[The Reference Backend](./the-reference.md)** — the primitive contract, the skeleton, and the backward oracle.
- **[The Phase Spine](../kernel/phase-spine.md)** — how the spec becomes a warp-specialized Blackwell kernel.
- **[The Faithfulness Gate](../authoring/faithfulness-gate.md)** — the frontend gate in full.
