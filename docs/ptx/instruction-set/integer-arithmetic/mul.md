---
title: "Integer Arithmetic Instructions: mul"
outline: [2, 4]
---

# 9.7.1.3. Integer Arithmetic Instructions: mul {#integer-arithmetic-instructions-mul}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-mul" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`mul`

Multiply two values.

Syntax

``` ptx
mul.mode.type  d, a, b;

.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

Description

Compute the product of two values.

Semantics

``` ptx
t = a * b;
n = bitwidth of type;
d = t;            // for .wide
d = t<2n-1..n>;   // for .hi variant
d = t<n-1..0>;    // for .lo variant
```

Notes

The type of the operation represents the types of the `a` and `b` operands. If `.hi` or
`.lo` is specified, then `d` is the same size as `a` and `b`, and either the upper or lower
half of the result is written to the destination register. If `.wide` is specified, then `d` is
twice as wide as `a` and `b` to receive the full result of the multiplication.

The `.wide` suffix is supported only for 16- and 32-bit integer types.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
mul.wide.s16 fa,fxs,fys;   // 16*16 bits yields 32 bits
mul.lo.s16 fa,fxs,fys;     // 16*16 bits, save only the low 16 bits
mul.wide.s32 z,x,y;        // 32*32 bits, creates 64 bit result
```


---

← [Integer Arithmetic Instructions: sub](/ptx/instruction-set/integer-arithmetic/sub) &nbsp; | &nbsp; [Integer Arithmetic Instructions: mad](/ptx/instruction-set/integer-arithmetic/mad) →
