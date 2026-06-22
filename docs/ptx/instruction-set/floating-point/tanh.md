---
title: "Floating Point Instructions: tanh"
outline: [2, 4]
---

# 9.7.3.22. Floating Point Instructions: tanh {#floating-point-instructions-tanh}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-tanh" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`tanh`

Find the hyperbolic tangent of a value (in radians)

Syntax

``` ptx
tanh.approx.f32 d, a;
```

Description

Take hyperbolic tangent value of `a`.

The operands `d` and `a` are of type `.f32`.

Semantics

``` ptx
d = tanh(a);
```

Notes

`tanh.approx.f32` implements a fast approximation to FP32 hyperbolic-tangent.

Results of `tanh` for various corner-case inputs are as follows:

| Input | Result |
|-------|--------|
| -Inf  | -1.0   |
| -0.0  | -0.0   |
| +0.0  | +0.0   |
| +Inf  | 1.0    |
| NaN   | NaN    |

The maximum relative error over the entire floating point
range is 2⁻¹¹.
The subnormal numbers are supported.

Note

The subnormal inputs gets passed through to the output since the value of `tanh(x)` for small
values of `x` is approximately the same as `x`.

PTX ISA Notes

Introduced in PTX ISA version 7.0.

Target ISA Notes

Requires `sm_75` or higher.

Examples

``` ptx
tanh.approx.f32 ta, a;
```


---

← [Floating Point Instructions: ex2](/ptx/instruction-set/floating-point/ex2) &nbsp; | &nbsp; [Half Precision Floating-Point Instructions](/ptx/instruction-set/half-precision-floating-point/) →
