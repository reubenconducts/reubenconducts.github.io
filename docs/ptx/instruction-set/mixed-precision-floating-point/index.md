---
title: "Mixed Precision Floating-Point Instructions"
outline: [2, 4]
---

# 9.7.5. Mixed Precision Floating-Point Instructions {#mixed-precision-floating-point-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#mixed-precision-floating-point-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

Mixed precision floating-point instructions operate on data with varied floating point precision.
Before executing the specified operation, operands with different precision needs to be converted
such that all the instruction operands can be represented with a consistent floating-point precision.
The register variable to be used for holding a particular operand depends upon the combination of
the instruction types. Refer [Fundamental Types](/ptx/state-spaces-types-and-variables#fundamental-types) and
[Alternate Floating-Point Data Formats](/ptx/state-spaces-types-and-variables#alternate-floating-point-data-formats) for more details
around exact register operand to be used for a given data type.

The mixed precision floating point instructions are:

- `add`

- `sub`

- `fma`

Mixed precision `add`, `sub`, `fma` support saturation of results to the range \[0.0, 1.0\],
with `NaN` being flushed to positive zero.

**Instructions in this family (each linked to its own page):**

- [9.7.5.1 Mixed Precision Floating Point Instructions: add](/ptx/instruction-set/mixed-precision-floating-point/add)
- [9.7.5.2 Mixed Precision Floating Point Instructions: sub](/ptx/instruction-set/mixed-precision-floating-point/sub)
- [9.7.5.3 Mixed Precision Floating Point Instructions: fma](/ptx/instruction-set/mixed-precision-floating-point/fma)


---

← [Half Precision Floating Point Instructions: ex2](/ptx/instruction-set/half-precision-floating-point/ex2) &nbsp; | &nbsp; [Mixed Precision Floating Point Instructions: add](/ptx/instruction-set/mixed-precision-floating-point/add) →
