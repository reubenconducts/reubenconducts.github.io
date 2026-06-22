---
title: "Mixed Precision Floating Point Instructions: sub"
outline: [2, 4]
---

# 9.7.5.2. Mixed Precision Floating Point Instructions: sub {#mixed-precision-floating-point-instructions-sub}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#mixed-precision-floating-point-instructions-sub" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`sub`

Subtract one value from another.

Syntax

``` ptx
sub{.rnd}{.sat}.f32.atype  d, a, c;

.atype = { .f16, .bf16};
.rnd   = { .rn, .rz, .rm, .rp };
```

Description

Converts input operand `a` from `.atype` into `.f32` type. The converted value is then
used for the subtraction. The resulting value is stored in the destination operand `d`.

Semantics

``` ptx
d = convert(a) - c;
```

Notes

Rounding modifiers:

`.rn`  
mantissa LSB rounds to nearest even

`.rz`  
mantissa LSB rounds towards zero

`.rm`  
mantissa LSB rounds towards negative infinity

`.rp`  
mantissa LSB rounds towards positive infinity

The default value of rounding modifier is `.rn`. Note that an `sub` instruction with an explicit
rounding modifier is treated conservatively by the code optimizer. An `sub` instruction with no
rounding modifier defaults to round-to-nearest-even and may be optimized aggressively by the code
optimizer. In particular, `mul`/`sub` sequences with no rounding modifiers may be optimized to
use fused-multiply-add instructions on the target device.

Subnormal numbers:  
By default, subnormal numbers are supported.

Saturation modifier:  
`sub.sat` clamps the result to \[0.0, 1.0\]. `NaN` results are flushed to `+0.0f`.

PTX ISA Notes

`sub.f32.{f16/bf16}` introduced in PTX ISA version 8.6.

Target ISA Notes

`sub.f32.{f16/bf16}` requires `sm_100` or higher.

Examples

``` ptx
.reg .f32 fc, fd;
.reg .f16 ha;
sub.rz.f32.f16.sat   fd, ha, fc;
```


---

← [Mixed Precision Floating Point Instructions: add](/ptx/instruction-set/mixed-precision-floating-point/add) &nbsp; | &nbsp; [Mixed Precision Floating Point Instructions: fma](/ptx/instruction-set/mixed-precision-floating-point/fma) →
