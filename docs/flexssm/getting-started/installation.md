---
title: Installation
description: Get the FlexSSM research code, check your Python and PyTorch versions, and understand which backend your hardware supports.
---

# {{ $frontmatter.title }}

FlexSSM is a **research repository**, not a published PyPI package. You get it by cloning the repo and installing it in editable mode. The pure-PyTorch reference runs anywhere; the fused Blackwell kernel needs specific hardware. This page covers both.

## Get the code

Clone the repository and install the package (`flex-ssm`) in editable mode, so your changes to the source take effect without reinstalling:

```bash
git clone <flex-linear-attention-repo-url>
cd flex-linear-attention
uv pip install -e .          # or: pip install -e .
```

The package directory is `flexssm/` inside the repo, and that is the import name:

```python
from flexssm.frontend import recurrence, decay, outer
```

For development — the linter and test suite — install the optional `dev` extra:

```bash
uv pip install -e ".[dev]"   # adds ruff + pytest
```

::: aside No `pip install flexssm`
There is no published wheel. The editable install above is the supported path, and it is what the examples and tests assume. Don't expect `pip install flex-ssm` from an index to work.
:::

## Requirements

The hard dependencies are small and verifiable from `pyproject.toml`:

| Requirement | Version | Notes |
|---|---|---|
| **Python** | `>=3.10` | the IR uses `from __future__ import annotations` and `match`-era typing |
| **PyTorch** | `torch>=2.2` | the only runtime dependency |

That is the entire dependency list for the library and the reference backend — no CUDA toolkit, no compiler, no extension build. The reference is pure PyTorch.

## Two backends, two hardware stories

FlexSSM compiles every authored recurrence down two parallel paths (see [The Pipeline](../architecture/pipeline.md)). They have very different hardware needs.

### Reference backend — runs anywhere

The **validated PyTorch reference** (`flexssm/core`, `flexssm/backward`) is the correctness oracle: a chunkwise forward and a certified backward, written in ordinary PyTorch. It runs on **any device PyTorch supports — CPU included**. This is the code path you get when you call a compiled recurrence directly, and the same code the [faithfulness gate](../authoring/faithfulness-gate.md) checks your authored math against on fp64 inputs. If all you want is to author a variant, classify it, and validate it, the requirements above are everything you need.

### Fused kernel — requires Blackwell

The fused kernel is a single `const_expr`-specialized CuTe-DSL kernel (`FlexSSMPrefillForwardSm100`) that targets **NVIDIA Blackwell — SM100 / SM103**. Running it requires:

- a **Blackwell GPU** (the reference machine for the repo is a GB300, Blackwell Ultra / `sm_103`);
- the **CuTe-DSL / CUTLASS** toolchain the kernel compiles through.

::: aside Hardware honesty
The kernel and the GDN benchmark were tuned on Blackwell, and absolute latencies do not transfer across SKUs even within the family — the FlashInfer and contest kernels were originally tuned for B200 (`sm_100`), so they do not reproduce the published B200 leaderboard numbers on a GB300 (`sm_103`). If you are not on Blackwell, the reference backend is your path; everything in the [Quickstart](./quickstart.md) through step 3 works without a GPU.
:::

The exact CuTe-DSL toolchain pinning is not part of the published install metadata, so treat the kernel toolchain as a separate, machine-specific setup rather than something `uv pip install -e .` provisions for you. The kernel's status is tracked per-variant in the [Variant Zoo](../variants/zoo.md): the diagonal and delta families are green against fp64 oracles on Blackwell, while several further variants are authored and lower to specs with kernel bodies still in progress.

## Verify the install

The fastest check that the package imports and the frontend works — no GPU required — is to author and classify a recurrence:

```python
from flexssm.frontend import recurrence, decay, outer

@recurrence
def gla(S, q, k, v, *, gk):
    S = decay(gk) * S + outer(k, v)
    return S, q @ S

print(gla.verdict)   # pure-Python classification, no torch/GPU touched
```

If that prints an admissibility verdict, the frontend is installed and working. To exercise the reference backend, run it on small random tensors as in [Quickstart](./quickstart.md) step 3. The repo's `tests/` suite (notably `tests/worked_example.py`, an authoring tutorial) is the canonical end-to-end check once `pytest` is installed.

## Next steps

- **[Quickstart](./quickstart.md)** — author and run your first recurrence in five lines.
- **[The Recurrence Model](../concepts/recurrence-model.md)** — the affine-in-state IR and the four generators.
- **[The Variant Zoo](../variants/zoo.md)** — which variants run the fused kernel today.
