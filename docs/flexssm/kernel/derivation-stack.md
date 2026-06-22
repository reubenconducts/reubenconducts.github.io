---
title: The Derivation Stack
description: How config → plans → checks → kernel turns a variant into derived facts — the four planners, the dataflow graph and its parity-aliasing soundness law, and the five off-GPU gates.
---

# {{ $frontmatter.title }}

The [phase spine](./phase-spine.md) explains how one kernel body absorbs every variant through `const_expr`. But a kernel is more than its body: it has a warp roster, a register split, a shared-memory layout, a TMEM budget, and a pipeline protocol — all of which differ between variants and all of which, on Blackwell, cost real debugging time to get wrong. The **derivation stack** is the discipline that keeps those operational facts honest. It is also the literal shape of the source tree.

::: theorem The rule
Anything that differs between two variants must be **(a)** an `SSMKernelSpec` field, **(b)** a value a planner derives from one, or **(c)** a `const_expr` fork in device code keyed on (a) or (b). A literal in kernel code that would change if the variant changed is a bug. An unimplemented fork must fail at **trace time** with the variant and the missing fork named — a plain `assert` the tracer hits at compile — never a silent wrong path, never a GPU fault.
:::

That rule is what makes the single kernel genuinely zoo-ready rather than a pile of N hard ports sharing a file. Everything operational flows downhill from the [spec](../architecture/the-spec.md):

```text
SSMKernelSpec   (SSMConfig math knobs × Schedule execution knobs × Problem shapes)
      │
   plans/        pure-Python, DSL-free derivation of every operational fact
      │
   checks/       off-GPU gates — all must pass before any change lands
      │
   kernel/<arch> the device kernel INTERPRETS the plans; it never re-derives
```

The directory tree mirrors this exactly: `config.py → plans/ → checks/ → kernel/sm100/`. The variant is defined at the top, its operational facts are derived in `plans/`, its contracts are enforced in `checks/`, and `kernel/sm100/` realizes the plans on hardware. The order of the directories *is* the order of the derivation — read top to bottom and you have read the kernel's reasoning.

## What is a fact, and where does it live

The stack enforces a **single source of truth per fact**. Stage counts live only in the dataflow plan; TMEM offsets only in the memory plan; warp IDs only in the roster. The constructor of `FlexSSMPrefillForwardSm100` calls `roster_for(cfg)`, `dataflow_for(cfg)`, and `memory_for(cfg, graph)` once and then *reads off* them — it never writes `self.smem_*_stages = <literal>`. A fact a kernel re-derives is a fact that can drift from its plan; the plans exist precisely so it cannot.

This is also why one plan feeds the next. `dataflow_for` builds the graph over the agents `roster_for` produced; `memory_for` realizes its SMEM and TMEM against that graph and re-derives the same byte sums independently, so the two derivations must agree or `validate()` raises. The plans are a small dependency DAG, not four parallel guesses.

## The four planners

For a given config, four pure-Python planners derive everything the device kernel needs. None of them imports the DSL or touches a GPU — they are ordinary Python you can run, print, and unit-test. They split cleanly along **WHO / HOW / WHERE**:

| Planner | File | Answers | Derives |
|---|---|---|---|
| **Roster** | `plans/sm100/roster.py` | **WHO** | warp roles, the per-warpgroup register split (pool-exact), threads/CTA |
| **Dataflow** | `plans/sm100/dataflow.py` | **HOW** | the `Agent`/`Pipe`/`Sink` graph — which pipes exist, their carriers, stages, sink slots |
| **Memory** | `plans/sm100/memory.py` | **WHERE** | the SMEM buffer table (→ the `SharedStorage` struct) and the TMEM region offsets |
| **Budget** | `plans/sm100/budget.py` | how many TMEM columns | the active accumulator/state regions and their lifetime-aware packing |

### Roster — WHO runs

The roster planner maps execution knobs to warp roles, and there are exactly two rosters today — both *derived*, neither hand-edited per variant:

- **single-CG_INTRA**: 12 warps / 384 threads — CG_INTRA `0–3`, CG_INTER `4–7`, mma `8`, tma `9`, gate `10`, epi `11`.
- **dual-CG_INTRA** (`cfg.dual_cg_intra`): 16 warps / 512 threads — a second chunk-alternating CG_INTRA subgroup (warps `4–7`) overlaps phase work across chunks; the rest shift up (CG_INTER `8–11`, mma `12`, tma `13`, gate `14`, epi `15`).

`RosterPlan.agents()` projects this onto the dataflow vocabulary: the `intra` agent carries `instances=2` exactly when the second subgroup exists, which is the signal the soundness analysis keys on.

The register split is checked to be **pool-exact** by construction. `validate()` asserts each `setmaxnreg` target is a multiple of 8 and `≥ 24`, and that the total exactly fills the device register pool:

$$
T_{\text{intra}} \cdot r_{\text{intra}} + T_{\text{inter}} \cdot r_{\text{inter}} + T_{\text{aux}} \cdot r_{\text{aux}} = \texttt{reg\_pool}.
$$

On a GB300 that pool is $64512$ ($64\text{K} - 1024$, established empirically). The measured presets are exact against it (`aux` = mma+tma+gate+epi = 4 warps = 128 threads in both rosters):

```python
# GDN (single-CG_INTRA): 4 intra warps, 4 inter warps, 4 aux warps
(4*32)*224 + (4*32)*256 + (4*32)*24   # cg_intra=224, cg_inter=256, aux=24
#  28672   +   32768    +    3072     = 64512   → exact

# KDA (dual-CG_INTRA): 8 intra warps (both subgroups), 4 inter warps, 4 aux warps
(8*32)*136 + (4*32)*208 + (4*32)*24   # cg_intra=136, cg_inter=208, aux=24
#  34816   +   26624    +    3072     = 64512   → exact
```

::: aside Why pool-exactness is a *law*, not a nicety
The `setmaxnreg` targets must bracket ptxas's base allocation (`base_regs = min(256, (reg_pool // threads_per_cta) // 8 * 8)`) and sum to the pool exactly. These are hardware laws that cost weeks to learn the hard way: a `setmaxnreg.inc` target *below* the launch allocation is an illegal instruction, and totals that don't sum to the pool spin forever. The roster planner asserts both off-GPU, before a kernel is ever built, so the failure is a Python `AssertionError` with the offending split named — not a silent hang on the GPU.
:::

### Dataflow — HOW it pipelines

The dataflow planner is the most load-bearing of the four, because the pipeline protocol is where the hardest Blackwell bugs live. Its vocabulary is arch-neutral (`plans/graph.py`) and reused by any future backend; the Blackwell realization (`plans/sm100/dataflow.py`) maps a spec to a concrete graph over the warp roster and the tcgen05/TMEM carriers. It is covered in full [below](#the-dataflow-graph).

The key discipline: a knob whose dataflow has **not been designed** does not silently produce a half-graph — `dataflow_for` raises `NotImplementedError` with the missing piece named. Today that guards rank-$r$ MIMO drive streams (`mimo_rank != 1`), ridge readout (`readout != LINEAR`), the rank-$r$ joint triangular solve (`lowrank_rank > 1`), and the un-designed compositions of rotation / 2-tap with a scalar gate or delta solve. *A config is only as real as its graph.*

### Memory — WHERE it lives

`memory_for(cfg, graph)` produces two tables. The **SMEM table** is an ordered list of `SmemBuffer(name, dtype, elems, pipe, align)` rows — one buffer per pipe that needs backing store; a variant that lacks a buffer simply lacks the row, so the `@cute.struct` `SharedStorage` is *generated* from the table with no zero-cosize placeholders. `stream_buffers` is shared with `dataflow_for`, so the byte sums in the graph and the layout in the memory plan cannot drift — `validate()` re-checks them per pipe and asserts the total fits `dev.smem_per_cta`.

The **TMEM table** realizes `budget.tmem_region_list(cfg)` into concrete column offsets. The delta family's regions are all co-live, so they are laid out sequentially (state at offset 0); the diagonal family uses the same lifetime-aware first-fit packer as the budget planner. `memory_for` then asserts its packed footprint equals `budget.tmem_cols(cfg)` exactly — two independent column counts that must match — and exposes occupancy:

```python
def cta_per_sm(self, dev=DEFAULT) -> int:
    return 2 if self.tmem_cols() <= dev.tmem_cols // 2 else 1
```

A diagonal-family config that packs into `≤ 256` columns regains **2 CTA/SM** — an occupancy dimension GDN/KDA, which fill all 512, cannot reach.

### Budget — HOW MANY TMEM columns

`plans/sm100/budget.py` is the spec-side estimate of the active TMEM regions. `tmem_region_list(cfg)` returns `(name, columns, live_phase_lo, live_phase_hi)` tuples over the coarse chunkwise phase windows `PREP, SCORE, SOLVE, STATE, OUT`. The delta family lists five co-live regions (`state`, `q_state`, `state_inp`, `shared_acc`, `shared_inp`); the diagonal family lists the "GDN-minus-solve" subset; and extra knobs append regions (`lowrank_joint` for rank-$r$ delta, `mimo_drive` for rank-$R$ MIMO, `gram_hkk` for MesaNet's ridge). `tmem_cols(cfg)` is a greedy first-fit packer that lets two regions share columns iff their live phases are disjoint; `tmem_alloc_cols(cfg)` rounds up to the power-of-two the TMEM allocator requires. The Blackwell column cap is **512**.

## The device side this all feeds

`DeviceSpec` (`plans/device.py`) is the one place a hardware number is allowed to live; no planner or kernel module may carry a literal hardware constant. Every planner takes a `DeviceSpec` (defaulting to the dev box) so a new part is a new table row, and `from_torch()` can backfill a live spec from the driver.

| Part | `sm_arch` | SMs | reg pool | SMEM/CTA | TMEM cols |
|---|---|---|---|---|---|
| **GB300** (default) | `sm_103a` | 152 | 64512 | 232448 B | 512 |
| **B200** | `sm_100a` | 148 | 64512 | 232448 B | 512 |
| **H100** | `sm_90a` | 132 | 64512 | ~227 KB | 0 |
| **H200** | `sm_90a` | 132 | 64512 | ~227 KB | 0 |

The Hopper rows carry `tmem_cols = 0` — there is no tensor memory; wgmma accumulates in registers. They exist for arch dispatch and the sm90 skeleton, not for a realized kernel; the `reg_pool` there is a placeholder. The tuning fields (`hbm_gbps`, `bf16_tflops`, …) are populated only where measured (`None` otherwise) and feed the roofline and, later, the autotuner's cost model.

## The dataflow graph

`plans/graph.py` is the *language* every warp-specialized backend shares; `plans/sm100/dataflow.py` is the Blackwell sentence written in it. The vocabulary is small and exact.

::: definition Dataflow graph
A **`DataflowGraph`** is a directed hypergraph of **Agents** and **Pipes**.

- An **`Agent`** is a warp role (a graph vertex), with a warp count, a register budget, and an `instances` count. `instances = 2` denotes a **chunk-alternating subgroup pair** — two instances that own alternate chunks, which is precisely the shape that triggers the parity-aliasing analysis below. `threads = 32 * warps`.
- A **`Pipe`** is one async pipeline: a directed hyperedge from a producing agent to its sinks, carrying one `mbarrier` full/empty pair set. It records its **`Carrier`** (which `cutlass.pipeline` class moves the data), its **`stages`** count, its **`Medium`** (`SMEM`, `TMEM`, or `NONE` for a pure-ordering pipe), its `smem_bytes`/`tmem_cols` footprint, the `bytes_per_chunk` its producer must move, and its **`both_consume`** flag.
- A **`Sink`** is one logical drain slot of a pipe per chunk, naming the agent(s) that *jointly arrive* on that slot's release. `count` is slots per chunk — an `int`, or a symbolic `str` (e.g. `"valid_state"`) for a runtime-guarded count.
:::

The carrier enum names the exact `cutlass.pipeline` class and so encodes the handshake: `TMA_UMMA` (`PipelineTmaUmma` — TMA bulk load into a UMMA consumer), `TMA_ASYNC` (TMA into thread consumers, per-warp release), `CP_ASYNC` (a zero-register `cp.async` producer), `ASYNC` (a plain thread producer), `ASYNC_UMMA` (thread producer → UMMA consumer via `tcgen05.commit`), and `UMMA_ASYNC` (UMMA producer → thread consumers). Two frozensets classify them: `ENGINE_CARRIERS` (producer is an async copy engine, no register cost on the producing warp) and `WARP_GRAIN_RELEASE` (consumer release is one lane-0 arrive *per warp*). These distinctions feed the arrive-count derivations (`commit_count`, `release_count`) and the soundness rules directly — the carrier is not decoration, it is the protocol.

Everything variant-specific about the protocol appears or disappears as a function of the spec. The gate-load pipe exists iff `gate_kind != NONE`; the cumsum-ready pipe (`cs_ready`) iff the gate is per-channel diagonal (a `carry_vector` forwarding); the inverse-ready, masked-score, and per-channel forwarding pipes (`a_inv_ready`, `qk_ready`, `scores_ops`, `kdrive_ops`) iff `solve_kind = TRIANGULAR`; rotation (`theta_final`), MIMO, and 2-tap (`load_kbeta`, `load_vbeta`, `trap_*_ops`, …) each add their own load and forwarding pipes. The graph is the single source of truth for which pipes exist and what carries them, and `make_pipelines` in the kernel is a loop-interpreter over it.

## The parity-aliasing soundness law

Concurrent `mbarrier` pipelines have one subtle failure mode — paid for empirically in a multi-week race hunt — that the dataflow planner now checks mechanically.

::: definition Parity-aliasing law
An `mbarrier` parity wait is sound **only while the waiter stays within $\pm 1$ phase of the barrier**. A participant that drifts 2 phases behind false-passes — the parity aliases to "already completed", and the consumer reads stale data (a race). A barrier that runs 2 phases ahead of a late waiter deadlocks it — the parity aliases to "not yet completed".
:::

With two chunk-alternating CG_INTRA instances sharing stages, a skip-advancing consumer can drift either way, so the law has real teeth. `check_soundness(graph)` classifies each `(pipe, draining-agent)` pair — and each producer — into one `Verdict`, and `violations(graph)` keeps only the ones that fail:

::: theorem The four safe shapes (and two failures)
A pipe drained by a chunk-alternating agent (`instances ≥ 2`) is **sound** in exactly these ways:

- **`SOUND_PRODUCER`** — *producer self-anchors*: the acquire→commit→release chain caps drift, so pure advance-skipping is safe on the producing side.
- **`SOUND_SERIAL`** — *single serial consumer* (`instances < 2`): always sound.
- **`SOUND_STAGE_PRIVATE`** — `stages == instances` with one slot/chunk (`walk_count == "1"`), so each alternating instance owns a parity-private stage.
- **`SOUND_BOTH_CONSUME`** (`both_consume=True`) — every instance *waits and releases* every stage, so waits are sequential and commits cannot outrun a waiter.

Otherwise the pair is **`UNSOUND_ALIAS`** and rejected (unless it carries a documented `waiver`, recorded as `WAIVED`). A separate rule rejects **`UNSOUND_LOW_REG_PRODUCER`**: a bulk thread-driven producer (`bytes_per_chunk > 2048`) in a thin warp (`regs < 40`) — a thread loop there cannot hide load latency and must ride `cp.async`/TMA.
:::

The thresholds are calibrated against real poles: the `LOW_REG_THREADS = 40` / `BULK_BYTES = 2048` cutoff sits between the 24-register gate warp running a 33 KB/chunk `ldg` loop (which cost ~2.4× total kernel time) and its harmless 256 B scalar-`beta` `ldg`. A graph that has alternating consumers on shared stages with none of the four protections is flagged and rejected. The check runs for **every preset's graph, off-GPU, before any kernel body exists** — the zoo's pipeline protocols are validated as *designs*.

The same graph also drives `skip_program(graph, agent)`, which derives the exact advance/wait/release walk an alternating subgroup runs for a chunk it does **not** own: a pure `ADVANCE` on producer-side and stage-private pipes, a `WAIT_RELEASE` (both-consume) where the non-owning instance is still a registered consumer of every stage. So the dual-CG_INTRA skip-walk can never drift from the plan — which is the bug that cost the original race — because the kernel's skip walk and the soundness verdict come from the same `DataflowGraph`.

## The off-GPU checks

Above the kernel sit five gates that run as plain Python — no DSL, no GPU — each invoked as `python -m flexssm.kernels.checks.<name>` and all of which must pass before any change lands.

| Check | Guards |
|---|---|
| `spec_snapshot` | a **field-identity** snapshot of every preset against a frozen `EXPECTED` table — catches accidental mutation of a variant's *values*, not just its spelling |
| `plan_check` | derives roster, dataflow, and memory for **every** preset; reports register splits, soundness verdicts, SMEM cap, TMEM columns, occupancy; asserts which designs are planned vs. unplanned |
| `dataflow_check` | diffs the GDN/KDA graphs against the working kernel as ground truth, and keeps the **negative tests** (the two production race bugs must stay rejected) |
| `design_check` | verifies the composition/metadata layer (gate / solve / `state_rank` / `has_chunk_solve`) is consistent, site bindings cover `SITES`, and the TMEM budget fits |
| `compile_check` | constructs `FlexSSMPrefillForwardSm100` for every preset, exercises the arch seam, and (when bodies land) attempts `cute.compile` |

**`spec_snapshot`** holds a literal dict of every field of every preset. `main()` rebuilds each preset, normalizes enums to their values, and diffs against `EXPECTED` key-by-key — so changing `kda`'s `num_regs_cg_intra` from `136`, or flipping `gdn`'s `varlen`, fails loudly. It also flags presets that appear in one set but not the other, so a new preset must be added to the snapshot *deliberately*.

**`plan_check`** is the zoo-wide sweep. It carries two classification sets: `EXPECTED_PLANNED` (the diagonal family `linear_attn`/`retnet`/`mamba2_ssd`/`gla`/`based`, the delta family `deltanet`/`gated_deltanet`/`gdn`/`kda`/`rwkv7`, and `rotation`/`trap`/`diag_trap`/`complex_ssm`) and `EXPECTED_UNPLANNED` (`rank2_delta` → "rank-r joint", `mimo`/`diag_mimo` → "MIMO", `mamba3` → "rotation", `mesanet` → "ridge"). A preset that derives a graph it shouldn't, *or* raises an `NotImplementedError` whose message lacks the expected missing-piece string, fails — so designs cannot silently appear or regress, and an un-designed knob must still name itself correctly.

**`dataflow_check`** locks the planner against the one kernel that actually runs. It hand-extracts the GDN (scalar) and KDA (per-channel, dual-CG_INTRA) ground-truth tables from `gated_delta_net_chunked.py` and diffs five things per variant: SMEM bytes per pipe, TMEM packing (must be exactly **512** for both), carrier + stages + both mbarrier arrive counts, the alternating skip-walk program, and protocol soundness (zero violations; KDA carries exactly the one documented `shared_acc/intra` waiver). Then come the **negative tests** — proof the checker still bites:

```python
# (a) drop both-consume on the dual-CG_INTRA gate → must flag the production race
bad = _mutate(kda, "load_gate", both_consume=False)
assert any(f.verdict is Verdict.UNSOUND_ALIAS for f in violations(bad))

# (b) move the 33 KB/chunk gate tile onto a thread loop in the 24-reg warp
bad = _mutate(kda, "load_gate", carrier=Carrier.ASYNC)
assert any(f.verdict is Verdict.UNSOUND_LOW_REG_PRODUCER for f in violations(bad))

# (c) strip shared_acc's waiver → the alternating consumer is unsound again
bad = _mutate(kda, "shared_acc", waiver="")
assert any(f.verdict is Verdict.UNSOUND_ALIAS for f in violations(bad))
```

These are the two real bugs that cost the original port, re-expressed as graph mutations the checker must reject — and a positive control (the scalar 256 B gate `ldg` must *stay* legal) so the volume threshold isn't merely vacuous.

**`design_check`** validates the metadata layer. Its `EXPECT` table pins `(gate_kind, solve_kind, state_rank, has_chunk_solve, rotation)` per preset — e.g. `gdn → (SCALAR, TRIANGULAR, 2, True, False)`, `gla → (DIAGONAL, NONE, 1, False, False)`. It asserts `SITE_AGENT.keys() == SITES` (a new factor site without an agent assignment fails here), spot-checks derived site bindings and operand rosters, and checks `tmem_alloc_cols(cfg) ≤ 512` as a *hard* requirement for implemented configs but only *informational* for stubs.

**`compile_check`** is the construction smoke test plus the arch seam. Stage 1 constructs `FlexSSMPrefillForwardSm100.from_config` for every preset (exercising `validate()` + roster + the TMEM ≤ 512 assert); a designed-but-not-implemented variant is reported as a clean `SKIP`, not a crash. Stage 1b checks routing: `sm_100a`/`sm_103a` → the Blackwell backend, `sm_90a` → the sm90 skeleton (whose launch surface and every plan entrypoint raise `NotImplementedError`), and unknown arches (`sm_120a`, `sm_80a`) reject. Stage 2 attempts `cute.compile` only when device bodies exist.

These gates are cheap and absolute. Because every operational fact is derived in Python, most ways to break a variant are caught before a kernel is even compiled, let alone launched. On-GPU, the families gate against their own fp64 oracles.

## Designed vs. implementable vs. implemented

The checks above turn on three distinct, separately-tracked statuses — confusing them is how a half-built variant masquerades as a working one:

::: definition Three statuses
- **Designed** (`is_designed`) — `dataflow_for(cfg)` derives a graph without raising. The protocol exists *as a validated design*. Most of the zoo is designed.
- **Implementable** (`implementability()`) — device kernel **bodies** exist for this config's forks (rank-1 delta with a scalar/diagonal gate, or the diagonal family with `feature_map = identity`, `score_build = tcgen05`, no output transform). This is the checklist `FlexSSMPrefillForwardSm100.__init__` enforces with a named `NotImplementedError`.
- **Implemented** (`is_implemented`) — *both*: a designed dataflow **and** existing bodies. Not a hand-maintained list; it is derived as `implementability()[0] and is_designed()`.
:::

So a variant can be designed but not implementable (its graph is sound, but no device body realizes a fork it needs — the diagonal family today), and a fork could be implementable in principle but only counts as implemented once its design also derives. `plan_check` reports the designed set, `design_check` budgets the implementable ones strictly, and `compile_check` constructs everything and lets the unimplemented ones SKIP — the three checks reading the same three predicates from three angles.

## The payoff

Stand back and the whole stack says one thing: **everything that differs between variants is a spec field, a planner derivation, or a `const_expr` fork** — nothing else. Adding a variant expressible in existing knobs is a row in `presets.py` (and the `spec_snapshot` table). Adding a new operand stream is a config binding plus one memory-plan row; its load pipe, sinks, and carrier derive. Adding a solve kind touches the dataflow plan, the solve operator, and a GEMM-chain fork. The marginal cost of variant #N is the re-derivation of its resource plan — which the planners do — plus the soundness check — which is mechanical — rather than a fresh hand-port. The shared chunkwise backbone is what makes the authoring dead-simple; the derivation stack is what keeps the resulting kernel performant and correct without re-paying the Blackwell tax each time.

## Where to go next

- **[The Phase Spine](./phase-spine.md)** — the one kernel and the `const_expr` specialization the plans feed.
- **[SM100 / Blackwell](./sm100.md)** — the tcgen05/TMEM realization the plans target.
- **[The Spec](../architecture/the-spec.md)** — the `SSMKernelSpec` the whole stack derives from.
- **[The Engine](../architecture/the-engine.md)** — how a lowered config reaches the kernel.
