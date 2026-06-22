---
title: "Floating Point Instructions: neg"
outline: [2, 4]
---

# 9.7.3.10. Floating Point Instructions: neg {#floating-point-instructions-neg}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-neg" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`neg`

Arithmetic negate.

Syntax

``` ptx
neg{.ftz}.f32  d, a;
neg.f64        d, a;
```

Description

Negate the sign of `a` and store the result in `d`.

Semantics

``` ptx
d = -a;
```

Notes

Subnormal numbers:

`sm_20+`  
By default, subnormal numbers are supported.

`neg.ftz.f32` flushes subnormal inputs and results to sign-preserving zero.

`sm_1x`  
`neg.f64` supports subnormal numbers.

`neg.f32` flushes subnormal inputs and results to sign-preserving zero.

`NaN` inputs yield an unspecified `NaN`. Future implementations may comply with the IEEE 754
standard by preserving payload and modifying only the sign bit.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

`neg.f32` supported on all target architectures.

`neg.f64` requires `sm_13` or higher.

Examples

``` ptx
neg.ftz.f32  x,f0;
```


---

← [Floating Point Instructions: abs](/ptx/instruction-set/floating-point/abs) &nbsp; | &nbsp; [Floating Point Instructions: min](/ptx/instruction-set/floating-point/min) →
