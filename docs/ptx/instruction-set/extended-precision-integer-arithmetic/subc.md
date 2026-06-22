---
title: "Extended-Precision Arithmetic Instructions: subc"
outline: [2, 4]
---

# 9.7.2.4. Extended-Precision Arithmetic Instructions: subc {#extended-precision-arithmetic-instructions-subc}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#extended-precision-arithmetic-instructions-subc" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`subc`

Subtract one value from another, with borrow-in and optional borrow-out.

Syntax

``` ptx
subc{.cc}.type  d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

Description

Performs integer subtraction with borrow-in and optionally writes the borrow-out value into the
condition code register.

Semantics

``` ptx
d = a  - (b + CC.CF);
```

if `.cc` specified, borrow-out written to `CC.CF`

Notes

No integer rounding modifiers.

No saturation.

Behavior is the same for unsigned and signed integers.

PTX ISA Notes

32-bit `subc` introduced in PTX ISA version 1.2.

64-bit `subc` introduced in PTX ISA version 4.3.

Target ISA Notes

32-bit `subc` is supported on all target architectures.

64-bit `subc` requires `sm_20` or higher.

Examples

``` ptx
@p  sub.cc.u32   x1,y1,z1;   // extended-precision subtraction
@p  subc.cc.u32  x2,y2,z2;   // of two 128-bit values
@p  subc.cc.u32  x3,y3,z3;
@p  subc.u32     x4,y4,z4;
```


---

← [Extended-Precision Arithmetic Instructions: sub.cc](/ptx/instruction-set/extended-precision-integer-arithmetic/sub-cc) &nbsp; | &nbsp; [Extended-Precision Arithmetic Instructions: mad.cc](/ptx/instruction-set/extended-precision-integer-arithmetic/mad-cc) →
