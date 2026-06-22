---
title: Cookbook
description: Five runnable walkthroughs — author a recurrence, verify it, and run it on the FlexSSM kernel.
---

# {{ $frontmatter.title }}

The `examples/` directory holds five runnable files. Each authors one timestep of a recurrence as ordinary math on a state, lets the compiler lower it to an `SSMKernelSpec`, and runs it on the **same chunkwise kernel backbone** — no new device code per variant. They are the thesis made concrete: dead-simple authoring, performant kernels.

Each is launched with `python -m examples.<name>`:

```bash
CUDA_VISIBLE_DEVICES=3 python -m examples.new_variant   # or .mamba2 / .gdn / .kda
python -m examples.mamba3                                 # reference-only; runs anywhere
```

The flagship trio (`mamba2`, `gdn`, `kda`) needs an SM100 (Blackwell) GPU for the verify/run steps; authoring and classification run anywhere. `mamba3` runs its chunkwise reference on the CPU. The complementary prequel, `tests/worked_example.py`, checks the same authoring surface against the pure-PyTorch chunkwise *reference* with no GPU at all.

## Mamba-2 / SSD

`examples/mamba2.py` authors **State-Space Duality** (Dao & Gu, 2024) — a linear attention with one *scalar* forget gate per token, run at SSD's native wide tile (chunk 128, $d_k = d_{\text{state}} = 64$):

$$S_t = a_t\, S_{t-1} + k_t v_t^\top, \qquad o_t = q_t S_t.$$

```python
from flexssm.frontend import outer, recurrence, scalar

@recurrence
def mamba2(S, q, k, v, *, a):
    S = scalar(a) * S + outer(k, v)  # scalar decay carry, then the k·v write
    return S, q @ S
```

**What it demonstrates.** The chunk geometry is not kernel code — it's a `Schedule` and a `Problem`. The example lowers `mamba2.ir` with `Schedule(chunk_size=128)` and `Problem(d_k=64, d_v=128)` to reach SSD's wide tile, and the unchanged kernel serves it. (`presets.mamba2_ssd()` is the same composed spec, ready-made.)

**Validation guarantee.** fp64-verified: `mamba2.verify(spec=spec)` checks authored math against the chunkwise reference, and the reference against the SM100 kernel, at fp64.

## Gated DeltaNet (GDN)

`examples/gdn.py` authors **GDN** (Yang et al., 2024) — the delta rule with a scalar forget gate and L2-normalized keys, i.e. a per-chunk triangular solve composed with a scalar decay:

$$S_t = a_t\, S_{t-1}\big(I - \beta_t \hat k_t \hat k_t^\top\big) + \beta_t \hat k_t v_t^\top, \quad \hat k = \text{L2-norm}(k), \qquad o_t = \hat q_t S_t.$$

```python
from flexssm.frontend import l2norm, outer, recurrence, scalar

@recurrence
def gdn(S, q, k, v, *, g, beta):
    kf, qf = l2norm(k), l2norm(q)
    S = scalar(g) * S + outer(beta, kf @ S) + outer(kf, v)
    return S, qf @ S
```

`l2norm` is the q/k feature map (it normalizes the key for every use, the delta erase included); `scalar(g)` is the forget gate; `outer(beta, kf @ S)` is the rank-1 delta erase (subtract what memory holds at the L2-normed key); `outer(kf, v)` is the write.

**What it demonstrates.** GDN is the FlashInfer benchmark target, so FlexSSM keeps a vendor-faithful mirror of that kernel (`flexssm.gdn_sm100`). The example also shows the declarative [`build(...)` door](../authoring/two-doors.md) assembling the identical recurrence — `@recurrence` and `build` lower to the same primitives.

**Validation guarantee.** The strongest in the library: `gdn.verify()` runs *both* gates — the faithfulness gate (authored math vs. chunkwise reference, fp64) *and* the kernel oracle, which is **exact bit equality** — output *and* final state — with the shipped vendor kernel, not an fp64 tolerance.

## Kimi Delta Attention (KDA)

`examples/kda.py` authors **KDA** (Moonshot, 2025) — GDN's richer cousin, with the scalar forget gate promoted to a *per-channel* (diagonal) gate over the same L2-normalized rank-1 delta rule:

$$S_t = \mathrm{diag}(g_t)\, S_{t-1}\big(I - \beta_t \hat k_t \hat k_t^\top\big) + \beta_t \hat k_t v_t^\top, \qquad o_t = \hat q_t S_t.$$

```python
from flexssm.frontend import decay, l2norm, outer, recurrence

@recurrence
def kda(S, q, k, v, *, g, beta):
    kf, qf = l2norm(k), l2norm(q)
    S = decay(g) * S + outer(beta, kf @ S) + outer(kf, v)
    return S, qf @ S
```

**What it demonstrates.** Exactly *one* line changes from GDN: `scalar(g)` → `decay(g)` (per-channel). No new kernel code — the per-channel gate is a different `SSMKernelSpec`, which the planners schedule differently (KDA's preset uses the dual-`cg_intra` protocol at a measured register split). This is the backbone paying off: a generator swap, not a rewrite.

**Validation guarantee.** Like GDN, KDA is **bit-for-bit identical** to the vendor flashinfer kernel (it is the second variant that kernel grew, behind a `gate_kind` flag), and `kda.verify()` certifies it.

## Mamba-3

`examples/mamba3.py` authors **Mamba-3's complex SSM** (Lahoti et al., 2026) — a per-complex-channel magnitude decay composed with a data-dependent rotation, the largest *commutative* transition family:

$$S_t = R(\theta_t)\,\mathrm{diag}(e^{g_t})\, S_{t-1} + k_t v_t^\top, \quad |\lambda| \le 1, \qquad o_t = q_t S_t.$$

```python
from flexssm.frontend import decay, outer, recurrence, rotate

@recurrence
def mamba3(S, q, k, v, *, g, theta):
    S = rotate(theta) * (decay(g) * S) + outer(k, v)
    return S, q @ S
```

`rotate(theta)` is the data-dependent RoPE frame rotation ($\mathbb{R}\mathrm{ot}$); `decay(g)` is the per-channel magnitude ($\mathbb{D}$). The parentheses matter — the carry is (rotation ∘ diagonal) applied to $S$, *then* the $k v^\top$ write is added.

**What it demonstrates.** Because per-complex-channel magnitude and rotation commute, products compose by a cumulative sum (the Baker–Campbell–Hausdorff first term): the carry stays $O(d)$ and the cross-chunk combine is a cheap scan, not a GEMM. The example also runs the declarative `build(transition=(DiagonalGate("g"), RotationGate("theta")))` door and confirms it lowers to the same primitives. Mamba-3's two *other* innovations — the trapezoidal 2-tap drive and the rank-$R$ MIMO drive — are drive-side, leaving the scan untouched.

**Validation guarantee.** **fp64-verified at the reference.** The faithfulness gate checks the literal complex-SSM recurrence against its chunkwise lowering on random fp64 inputs at every chunk size (synthesizing the pair-constant magnitude the complex SSM requires); `tests/validate_mamba3.py` validates the drive-side pieces. The SM100 kernel specializes on the lowered spec (`presets.complex_ssm`); its rotation pipes land next — which is why Mamba-3 sits as 🟡 Stubbed in the [Zoo](./zoo.md).

## A brand-new variant

`examples/new_variant.py` authors a per-channel gated linear attention that is **not** a named preset — the GLA/HGRN2 family, composed fresh on the spot:

```python
from flexssm.frontend import decay, outer, recurrence

@recurrence
def vector_gated_attn(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)  # per-channel decay carry, then the k·v drive
    return S, q @ S                   # linear readout
```

**What it demonstrates.** The full end-to-end path with zero new device code: author once, `.verify()` runs both gates, `.prefill()` runs it on the unchanged kernel. It also shows the chunk geometry is *also* just config — the same plain linear attention lowered at chunk 128 / $d_k$ 64, a grid point no preset names.

**The two rejection walls.** The example's payoff is showing that the compiler discriminates between two *different* failures, each named:

```python
# (a) THEORY wall — a non-affine update has no chunkwise form at all
@recurrence
def nonlinear(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)
    S = S.relu()                       # ← illegal: nonlinear in the state
    return S, q @ S

print(nonlinear.verdict.admissible, nonlinear.verdict.reason)  # admissible=False, with the reason

# (b) ENGINEERING wall — admissible math, but no shipped kernel body
@recurrence
def ungated_deltanet(S, q, k, v, *, alpha, beta):
    S = S + outer(beta, alpha @ S) + outer(k, v)   # delta correction, no gate
    return S, q @ S

ungated_deltanet.verify()              # admissible (a chunkwise form exists)...
# ...but raises NotImplementedError: the kernel ships delta bodies only for the gated families
```

The **theory wall** rejects the `relu()` update at classification time — a non-affine op breaks affinity-in-state, so no chunkwise form exists. The **engineering wall** is downstream: `ungated_deltanet` is perfectly admissible (it's exactly the stubbed `deltanet` preset), but the current kernel ships rank-1 delta bodies only for the *gated* families, so `.verify()` raises `NotImplementedError` by name. One is a statement about the math; the other about the kernel build — and FlexSSM never conflates them or fails silently.

## Next steps

- **[The Variant Zoo](./zoo.md)** — the full status table behind these examples.
- **[The Two Doors](../authoring/two-doors.md)** — traced `@recurrence` vs. declarative `build()`, both used above.
- **[The Faithfulness Gate](../authoring/faithfulness-gate.md)** — what `.verify()` actually checks and why a mismatch raises.
