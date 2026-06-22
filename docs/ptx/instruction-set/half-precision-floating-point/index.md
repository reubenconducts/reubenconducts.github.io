---
title: "Half Precision Floating-Point Instructions"
outline: [2, 4]
---

# 9.7.4. Half Precision Floating-Point Instructions {#half-precision-floating-point-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

Half precision floating-point instructions operate on `.f16` and `.f16x2` register operands. The
half precision floating-point instructions are:

- `add`

- `sub`

- `mul`

- `fma`

- `neg`

- `abs`

- `min`

- `max`

- `tanh`

- `ex2`

Half-precision `add`, `sub`, `mul`, and `fma` support saturation of results to the range
\[0.0, 1.0\], with `NaN`s being flushed to positive zero. Half-precision instructions return an
unspecified `NaN`.

**Instructions in this family (each linked to its own page):**

- [9.7.4.1 Half Precision Floating Point Instructions: add](/ptx/instruction-set/half-precision-floating-point/add)
- [9.7.4.2 Half Precision Floating Point Instructions: sub](/ptx/instruction-set/half-precision-floating-point/sub)
- [9.7.4.3 Half Precision Floating Point Instructions: mul](/ptx/instruction-set/half-precision-floating-point/mul)
- [9.7.4.4 Half Precision Floating Point Instructions: fma](/ptx/instruction-set/half-precision-floating-point/fma)
- [9.7.4.5 Half Precision Floating Point Instructions: neg](/ptx/instruction-set/half-precision-floating-point/neg)
- [9.7.4.6 Half Precision Floating Point Instructions: abs](/ptx/instruction-set/half-precision-floating-point/abs)
- [9.7.4.7 Half Precision Floating Point Instructions: min](/ptx/instruction-set/half-precision-floating-point/min)
- [9.7.4.8 Half Precision Floating Point Instructions: max](/ptx/instruction-set/half-precision-floating-point/max)
- [9.7.4.9 Half Precision Floating Point Instructions: tanh](/ptx/instruction-set/half-precision-floating-point/tanh)
- [9.7.4.10 Half Precision Floating Point Instructions: ex2](/ptx/instruction-set/half-precision-floating-point/ex2)


---

← [Floating Point Instructions: tanh](/ptx/instruction-set/floating-point/tanh) &nbsp; | &nbsp; [Half Precision Floating Point Instructions: add](/ptx/instruction-set/half-precision-floating-point/add) →
