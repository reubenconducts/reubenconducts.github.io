---
title: "Extended-Precision Arithmetic Instructions: sub.cc"
outline: [2, 4]
---

# 9.7.2.3. Extended-Precision Arithmetic Instructions: sub.cc {#extended-precision-arithmetic-instructions-sub-cc}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#extended-precision-arithmetic-instructions-sub-cc" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`sub.cc`

Subtract one value from another, with borrow-out.

Syntax

``` ptx
sub.cc.type  d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

Description

Performs integer subtraction and writes the borrow-out value into the condition code register.

Semantics

``` ptx
d = a - b;
```

borrow-out written to `CC.CF`

Notes

No integer rounding modifiers.

No saturation.

Behavior is the same for unsigned and signed integers.

PTX ISA Notes

32-bit `sub.cc` introduced in PTX ISA version 1.2.

64-bit `sub.cc` introduced in PTX ISA version 4.3.

Target ISA Notes

32-bit `sub.cc` is supported on all target architectures.

64-bit `sub.cc` requires `sm_20` or higher.

Examples

``` ptx
@p  sub.cc.u32   x1,y1,z1;   // extended-precision subtraction
@p  subc.cc.u32  x2,y2,z2;   // of two 128-bit values
@p  subc.cc.u32  x3,y3,z3;
@p  subc.u32     x4,y4,z4;
```


---

← [Extended-Precision Arithmetic Instructions: addc](/ptx/instruction-set/extended-precision-integer-arithmetic/addc) &nbsp; | &nbsp; [Extended-Precision Arithmetic Instructions: subc](/ptx/instruction-set/extended-precision-integer-arithmetic/subc) →
