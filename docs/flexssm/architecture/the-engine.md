---
title: The Engine
description: The glue — lower, schedule, bind, compile, cache, gate, and the verbs that put an authored recurrence on the GPU.
---

# {{ $frontmatter.title }}

The engine is the glue between an authored recurrence and a running kernel: *recurrence in, runner out*. It owns the lowering to a [kernel spec](./the-spec.md), the one room where tensor conventions live, the `cute.compile` path, the disk cache, and the oracle gate. This page maps `flexssm/engine/`.

::: aside Torch enters here
The engine's *roots* are torch-free: `engine.lower` and `engine.schedule` import without PyTorch, so you can lower a recurrence and inspect its spec on a machine with no GPU. `engine.bind`, `engine.compile`, and `engine.verify` are where torch (and cutlass) are actually pulled in — they touch real tensors, fake descriptors, and the device. Classification is free; compilation is not.
:::

## Lowering — `lower` and `lower_to_spec`

`lower(rec)` rebinds a `Recurrence` to its `SSMConfig` (the math axis). It is total over the admissible IR — each generator maps to one knob — with the single carve-out being multi-step DeltaProduct, rejected with its theory anchor (no `SSMConfig` knob; run it on the reference backend). At the end it asserts the cross-layer invariant:

```python
assert cfg.state_rank == ir.state_rank(rec)   # both lowerings must agree
```

`lower_to_spec(rec, schedule, problem)` is the fully-bound version: it composes the lowered math with a `Schedule` (the structure-keyed default when none is given) and a `Problem` into an `SSMKernelSpec`. See [The Kernel Spec](./the-spec.md) for the three axes.

## Scheduling — `default_schedule`

`default_schedule(cfg)` returns the *minimal safe* schedule for a variant's structure, and the implementation is deliberately a two-line dispatch:

```python
def default_schedule(cfg: SSMConfig) -> Schedule:
    if cfg.solve_kind is SolveKind.TRIANGULAR:
        # delta family: state is TMEM-resident (RMW across chunks)
        return Schedule(state_in_tmem=True)
    return Schedule()
```

The delta family (`solve_kind=TRIANGULAR`) gets `state_in_tmem=True` because its state is read-modify-written across chunks in TMEM; everything else takes the bare `Schedule()` (state in registers, the SSD path). Crucially, performance optima — `dual_cg_intra`, the front/back/aux register split, chunk sizes — are **not** silently defaulted: they live in named example schedules (`docs/sm100-variant-lessons.md`), so the safe path never quietly enables an aggressive one. A default that picked an aggressive schedule would be a default that could silently regress; the engine refuses that bargain.

## Binding tensor conventions — `Binding`

`engine.bind` is the one room where layout conventions live. FlexSSM packs **token-major varlen** (the FlashInfer convention): one ragged batch of sequences laid out back-to-back along a single token axis, sliced by `cu_seqlens`. The full layout contract:

| Tensor | Shape | dtype / domain |
|---|---|---|
| `q`, `k` | `(total_tokens, H_q, d_k)` | io dtype |
| `v`, `out` | `(total_tokens, H_v, d_v)` | io dtype |
| `gate` (scalar) | `(total_tokens, H_v)` | float32, **decay** space |
| `gate` (per-channel) | `(total_tokens, H_v, d_k)` | float32, natural-**log** space |
| `beta` | `(total_tokens, H_v)` | float32 (triangular solve only) |
| `cu_seqlens` | `(num_seqs + 1,)` | int32 |
| `states` | `(num_seqs, H_v, d_v, d_k)` | state dtype — this is $S^\top$ (value-major) |

Three conventions are pinned here and nowhere else. **The gate-domain split:** a scalar gate arrives already in decay space (the warp logs it and prefix-sums in-kernel), while a per-channel gate arrives in natural-log space (the cumsum runs directly on the raw log tile). **The value-major state:** the carried state is stored transposed, $S^\top$ with shape `(num_seqs, H_v, d_v, d_k)`, so the device sees a $d_v$-major buffer. **Varlen packing:** `cu_seqlens` is the only thing that distinguishes one sequence from the next, so the kernel is segment-aware without a batch dimension.

The `Binding` dataclass is the **compile identity** — the `Problem` axis plus the constructor-bound runtime facts that change the artifact:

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
    sm_arch: str  # artifact differs by arch
```

::: definition The compile-cache key
The pair `(spec, binding)` *is* the cache-key boundary. Same spec + same binding ⇒ same compiled artifact. `Binding.from_tensors(spec, q, v, ...)` reads the runtime facts off the user's tensors — head counts $h_q = q.shape[1]$, $h_v = v.shape[1]$, the SM count and architecture from `torch.cuda.get_device_properties` — and checks $d_k, d_v$ against the spec, raising if the tensors and the spec disagree. Everything that would force a recompile lives in one of the two.
:::

The domain a coefficient must arrive in is itself a derived fact, exposed by `gate_arrival(spec)`: `'decay'` for a scalar gate, `'log'` for a per-channel gate, and `None` when the variant has no gate at all. The binder reads this to decide whether to apply an `exp()` to the incoming coefficient.

Compilation never allocates. `fake_descriptors(spec, binding)` builds zero-memory cute "fake tensors" carrying only layouts, dtypes, alignment, and dynamic-mode marks. The token dimension is built with `cute.sym_int64(divisibility=1)` — a **symbolic extent** — so one compiled runner serves any sequence length, while the inner head/depth extents stay static. The state descriptor is fully dynamic with $d_k$-divisible strides and a unit last mode, matching the runtime contiguous `(num_seqs, H, d_v, d_k)` layout. The descriptor set is built conditionally from the spec: `gate` appears only for a gated variant (scalar → `(tokens, H_v)`, diagonal → `(tokens, H_v, d_k)`), `beta` only under a triangular solve, `angles` only with rotation, the two `trap_*` taps only with a conv tap, and `initial_state` / `final_state` only when the binding flags request them.

## Compiling — `cute.compile` → `PrefillRunner`

`engine.compile` is the single compile path:

```text
spec × binding ──► backend_for(arch).prefill_forward   (the kernel class)
              ──► fake descriptors (zero-memory cute tensors)
              ──► fake env stream (tvm-ffi resolves torch's current stream per call)
              ──► cute.compile(--enable-tvm-ffi --opt-level 2) under @jit_cache
              ──► PrefillRunner
```

`prefill_runner(spec, binding)` is the public entry, memoized with `@functools.cache`. Before it touches any cache machinery it runs two pre-checks, so an unsupported spec raises a clear `NotImplementedError` rather than failing deep inside a file lock:

```python
@functools.cache
def prefill_runner(spec: SSMKernelSpec, binding: Binding) -> PrefillRunner:
    ok, why = spec.implementability()           # do device BODIES exist for this config?
    if not ok:
        raise NotImplementedError(f"{spec.name}: {why}")
    try:
        backend_for(binding.sm_arch).dataflow_for(spec)   # does a dataflow plan derive?
    except NotImplementedError as e:
        raise NotImplementedError(str(e)) from None
    return PrefillRunner(spec, binding, _compile_prefill(spec, binding), binding.num_sm)
```

`implementability()` is the kernel's own checklist — e.g. *"rank-1 delta bodies only"*, or *"diagonal-family bodies need feature_map=identity"* — surfaced verbatim. `dataflow_for` is the planner's separate question: does a dataflow even derive for this spec on this arch? Both gate the compile.

The actual compile is `_compile_prefill`, wrapped in `@jit_cache`. It asks `backend_for(binding.sm_arch).prefill_forward.from_config(...)` for the kernel class, builds the fake descriptors and a fake env stream, and calls `cute.compile(... options="--enable-tvm-ffi --opt-level 2")`:

```python
@jit_cache
def _compile_prefill(spec, binding):
    prefill_forward = backend_for(binding.sm_arch).prefill_forward
    kernel = prefill_forward.from_config(spec, num_sm=binding.num_sm, ...)
    d = fake_descriptors(spec, binding)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(kernel, d["q"], d["k"], d["v"], d.get("gate"), ...,
                        stream, options="--enable-tvm-ffi --opt-level 2")
```

The `PrefillRunner` is the compiled prefill kernel bound to one `(spec, binding)`. It owns a lazily-allocated tensormap **workspace** (sized by the backend's `get_workspace_size` and grown only when a call needs more), and it runs on **torch's current stream** — the fake env stream at compile time becomes the live torch stream per launch, resolved by tvm-ffi. Calling it dispatches torch tensors straight through to the kernel in a **fixed positional order**:

```python
self._compiled(q, k, v, gate, beta, angles, trap_gamma, trap_beta, out, cu_seqlens,
               initial_state, final_state, checkpoints, cu_checkpoints,
               checkpoint_every_n_tokens, scale, workspace)
```

Unused operands (e.g. `gate` for an ungated variant) are passed as `None`; the kernel was specialized to ignore them. The scale defaults to `spec.eff_scale` when the caller does not override it.

Today there is exactly one device kernel behind the SM100 path — `FlexSSMPrefillForwardSm100`, reached via `backend_for(binding.sm_arch).prefill_forward`. (The aspirational `ssm`-package rename and a generic `Runner` class described in the design notes are *not* the current code: the package is `flexssm`, the runner is `PrefillRunner`, and the convention object is `Binding`.)

### The cache

Compiles are cached by `(spec, binding)` at two layers. `@functools.cache` on `prefill_runner` is the in-process memo. Underneath, `@jit_cache` on `_compile_prefill` layers an in-memory dict over an **ahead-of-time `.o` disk cache** (a warm load is ~1 ms versus a cold re-JIT), with **per-key file locks** serializing cold compiles across processes so two processes never JIT the same artifact at once. The cache directory is **fingerprinted** over the `flexssm` and `quack` sources plus the cutlass / tvm-ffi versions — `compile.py` appends `flexssm`'s source root to `quack_cache.EXTRA_SOURCE_DIRS` before the first `jit_cache` call — so stale artifacts self-invalidate the moment you change the code. The relevant knobs are `QUACK_CACHE_ENABLED` (default on) and `QUACK_CACHE_DIR`.

## The oracle gate — `verify`

The first compile of every spec is gated against the fp64 math reference, with **zero per-variant code**. `oracle_check(spec)` synthesizes inputs from the spec's own knobs (`make_inputs` builds l2-normed `q`/`k`, a small `v`, and a gate/beta set keyed off `gate_kind` and `solve_kind`), runs the compiled kernel at a small shape (`H=4`, three chunks), and compares against an fp64 reference dispatched **by family**:

| Family | Oracle |
|---|---|
| trapezoidal tap (`conv_tap`) | fp64 sequential 2-tap oracle `fwd_trap` |
| diagonal (`solve_kind=NONE`) | fp64 reference `fwd_diag` |
| delta (`solve_kind=TRIANGULAR`) | fp64 sequential gated-delta oracle `fwd_delta` |
| otherwise | `(None, "no oracle wired")` — surfaced, never silent |

For the diagonal family `oracle_check` also handles rotation specially: it rotates `q`/`k` by $-\Theta$ (the cumulative RoPE angle) before calling `fwd_diag`, and rotates the returned state back by $+\Theta_L$ via `rot_state_rows`, exactly mirroring the reference's RoPE-frame bookkeeping. The tolerances are loose enough for bf16 io but tight enough to catch a real bug: **output error < 3e-2, state error < 6e-2**.

The verdict is three-valued: `True` (passed), `False` (mismatch — the run is *refused*), or `None` (no oracle wired — the kernel runs **ungated** but warns). The `engine.checks` module separately verifies, off-GPU, that every preset's authored recurrence *lowers* to its hand-built `SSMConfig` field-for-field — so definition, reference, oracle, and kernel spec cannot drift.

### `checks.py` — the zoo lowers to the presets

`engine.checks` is the off-GPU half of the no-drift guarantee. `the_zoo()` authors *every* preset as a recurrence — `linear_attn`, `retnet`, `mamba2_ssd`, `gla`, `based`, `deltanet`, `gated_deltanet`, `gdn`, `kda`, `rwkv7`, `rank2_delta`, `rotation`, `complex_ssm`, `mimo`, `diag_mimo`, `trap`, `diag_trap`, `mamba3`, `mesanet` — using the frontend's `build(...)` constructors (and the traced `@trace` door for `mamba3`, whose config-direct extras are authored as plain math). Then `main()` walks every authored recurrence, runs `lower(rec)`, and asserts the result equals `presets.ALL[name]().ssm` **field by field**:

```python
for name, rec in zoo.items():
    want = presets.ALL[name]().ssm
    got = lower(rec)
    if got != want:
        for f in fields(want):
            if getattr(got, f.name) != getattr(want, f.name):
                failures.append(f"{name}.{f.name}: lowered {...} != preset {...}")
```

It also fails loudly if any preset in `presets.ALL` has no authored recurrence in the zoo. This is the engine's central identity — *authored math == reference == hand-built config* — checked mechanically with `python -m flexssm.engine.checks`.

## The verbs

`engine.verbs` exposes the four verbs behind an authored recurrence. Outputs follow the FlashAttention convention — allocated when absent, written in place and returned when given.

| Verb | Status | What it does |
|---|---|---|
| `prefill` | **works** | lower → schedule → bind coeffs → first-compile oracle gate → `Binding.from_tensors` → cached `prefill_runner` → launch (opt out of the gate with `verify=False`) |
| `verify` | **works** | runs the faithfulness gate (authored math vs chunkwise reference) *and* the kernel oracle gate, returning a report dict |
| `backward` | reserved | the explicit-adjoint surface (FlashAttention-style `dq/dk/dv` args); raises `NotImplementedError` — the recurrence itself is differentiable today |
| `decode` | reserved | the single-token surface `(o_t, state)` with in-place state; raises `NotImplementedError` (no SM100 decode kernel yet) |

### `prefill`, end to end

`prefill(crec, q, k, v, **coeffs)` is the full forward path:

1. **Lower.** Build a `Problem` from the tensor shapes (`d_k`, `d_v`, `varlen` from whether `cu_seqlens` was given, `gqa` from $h_q \ne h_v$) and call `lower_to_spec(rec, schedule, problem)`. A `None` schedule takes the structure-keyed default.
2. **Pack.** Dense `(B, T, H, d)` inputs are reshaped to packed `(B·T, H, d)` with a synthesized `cu_seqlens = arange(0, B+1) * T`; packed `(N, H, d)` inputs are taken as-is. Dense `T` must be divisible by the schedule's `chunk_size`.
3. **Bind coefficients.** `_bind_coeffs` resolves the authored coefficient names to `(gate, beta)` under the arrival-domain transform (below).
4. **Gate the first compile.** `_first_compile_gate` runs the oracle the first time this spec is seen this process.
5. **Bind + compile.** `Binding.from_tensors` reads the runtime facts; `prefill_runner(spec, binding)` returns the cached runner.
6. **Launch.** Through `_Prefill.apply` if any input requires grad, otherwise directly.

`_bind_coeffs(rec, spec, dense, coeffs)` applies the **`gate_arrival` transform**: it finds the recurrence's decay key, and if the spec wants the gate in decay space it applies `g.exp()`, otherwise it keeps the log-space value as-is. It also pulls `beta` when the spec is `TRIANGULAR` (the rank-1 write scale). Any leftover coefficient is surfaced as an authoring error — *"unbound coefficients … the kernel has no operand for them"* — never silently dropped.

`_first_compile_gate(spec, verify_flag)` consults a process-level `_VERIFIED: set[SSMKernelSpec]`. If the spec has not been gated and `verify` is on, it runs `oracle_check`: `ok is False` raises `RuntimeError` and refuses to run; `ok is None` warns that the kernel runs **ungated**; either way the spec is added to `_VERIFIED` so the gate fires exactly once per spec.

### The autograd surface

`_Prefill` is a `torch.autograd.Function` whose `forward` launches the kernel and saves the activations. Its `backward` is **wired but raises**:

```python
class _Prefill(torch.autograd.Function):
    @staticmethod
    def forward(ctx, crec, spec, launch, o, s_out, q, k, v, state, gate, beta):
        launch()
        ctx.crec, ctx.spec = crec, spec
        ctx.save_for_backward(q, k, v, *(t for t in (state, gate, beta) if t is not None))
        return o, s_out

    @staticmethod
    def backward(ctx, d_o, d_s):
        raise NotImplementedError(f"{ctx.spec.name}: the gradient surface is wired but the "
                                  "certified-adjoint replay is not in yet ...")
```

::: aside Training today
Autograd is *wired* but the kernel adjoint is not in yet — `_Prefill.backward` raises with the coverage story. Training today differentiates **through the recurrence**: the authored function is differentiable end to end, so you call it (or `.compile()`) and `loss.backward()`. The certified-adjoint kernel replay is the reserved `backward` verb. Note that `prefill` refuses to mix the two: passing `out=` or `final_state=` while an input requires grad raises, because the training path allocates its own outputs.
:::

`verify(crec, spec=None)` runs both gates and returns a report: it calls `verify_faithful(crec)` (authored math vs the chunkwise reference) when the recurrence has a traced function, then `oracle_check(spec)` for the kernel. The kernel rung reports `PASS` / `UNGATED` / `FAIL`, and a hard `FAIL` raises. `backward` and `decode` are the two reserved verbs, each raising `NotImplementedError` with the design pointer.

## Where to go next

- **[The Kernel Spec](./the-spec.md)** — the `(spec)` half of the cache key, in detail.
- **[The Reference Backend](./the-reference.md)** — the oracle the gates check against.
- **[The Pipeline](./pipeline.md)** — where the engine sits end to end.
- **[The Phase Spine](../kernel/phase-spine.md)** — what `FlexSSMPrefillForwardSm100` actually runs.
