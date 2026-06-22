---
title: "Integer Arithmetic Instructions: rem"
outline: [2, 4]
---

# 9.7.1.9. Integer Arithmetic Instructions: rem {#integer-arithmetic-instructions-rem}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-rem" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`rem`

The remainder of integer division.

Syntax

``` ptx
rem.type  d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

Description

Divides `a` by `b`, store the remainder in `d`.

Semantics

``` ptx
d = a % b;
```

Notes

The behavior for negative numbers is machine-dependent and depends on whether divide rounds towards
zero or negative infinity.

Division by zero yields an unspecified, machine-specific value.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
rem.s32  x,x,8;    // x = x%8;
```


---

← [Integer Arithmetic Instructions: div](/ptx/instruction-set/integer-arithmetic/div) &nbsp; | &nbsp; [Integer Arithmetic Instructions: abs](/ptx/instruction-set/integer-arithmetic/abs) →
