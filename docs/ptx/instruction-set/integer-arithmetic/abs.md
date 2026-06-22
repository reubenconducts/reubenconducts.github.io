---
title: "Integer Arithmetic Instructions: abs"
outline: [2, 4]
---

# 9.7.1.10. Integer Arithmetic Instructions: abs {#integer-arithmetic-instructions-abs}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-abs" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`abs`

Absolute value.

Syntax

``` ptx
abs.type  d, a;

.type = { .s16, .s32, .s64 };
```

Description

Take the absolute value of `a` and store it in `d`.

Semantics

``` ptx
d = |a|;
```

Notes

Only for signed integers.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
abs.s32  r0,a;
```


---

← [Integer Arithmetic Instructions: rem](/ptx/instruction-set/integer-arithmetic/rem) &nbsp; | &nbsp; [Integer Arithmetic Instructions: neg](/ptx/instruction-set/integer-arithmetic/neg) →
