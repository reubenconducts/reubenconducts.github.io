---
title: "Mixed Precision Floating Point Instructions: fma"
outline: [2, 4]
---

# 9.7.5.3. Mixed Precision Floating Point Instructions: fma {#mixed-precision-floating-point-instructions-fma}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#mixed-precision-floating-point-instructions-fma" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`fma`

Fused multiply-add.

Syntax

``` ptx
fma.rnd{.sat}.f32.abtype  d, a, b, c;

.abtype = { .f16, .bf16};
.rnd    = { .rn, .rz, .rm, .rp };
```

Description

Converts input operands `a` and `b` from `.atype` into `.f32` type. The converted values
are then used to perform fused multiply-add operation with no loss of precision in the intermediate
product and addition. The resulting value is stored in the destination operand `d`.

Semantics

``` ptx
d = convert(a) * convert(b) + c;
```

Notes

`fma.f32.{f16/bf16}` computes the product of `a` and `b` to infinite precision and then adds
`c` to this product, again in infinite precision. The resulting value is then rounded to single
precision using the rounding mode specified by `.rnd`.

Rounding modifiers(no default):

`.rn`  
mantissa LSB rounds to nearest even

`.rz`  
mantissa LSB rounds towards zero

`.rm`  
mantissa LSB rounds towards negative infinity

`.rp`  
mantissa LSB rounds towards positive infinity

Subnormal numbers:  
By default, subnormal numbers are supported.

Saturation modifier:  
`fma.sat` clamps the result to \[0.0, 1.0\]. `NaN` results are flushed to `+0.0f`.

PTX ISA Notes

`fma.f32.{f16/bf16}` introduced in PTX ISA version 8.6.

Target ISA Notes

`fma.f32.{f16/bf16}` requires `sm_100` or higher.

Examples

``` ptx
.reg .f32 fc, fd;
.reg .f16 ha, hb;
fma.rz.sat.f32.f16.sat   fd, ha, hb, fc;
```


---

← [Mixed Precision Floating Point Instructions: sub](/ptx/instruction-set/mixed-precision-floating-point/sub) &nbsp; | &nbsp; [Comparison and Selection Instructions](/ptx/instruction-set/comparison-and-selection/) →
