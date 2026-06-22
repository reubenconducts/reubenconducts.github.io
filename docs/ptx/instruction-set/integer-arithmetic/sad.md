---
title: "Integer Arithmetic Instructions: sad"
outline: [2, 4]
---

# 9.7.1.7. Integer Arithmetic Instructions: sad {#integer-arithmetic-instructions-sad}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-sad" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`sad`

Sum of absolute differences.

Syntax

``` ptx
sad.type  d, a, b, c;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

Description

Adds the absolute value of `a-b` to `c` and writes the resulting value into `d`.

Semantics

``` ptx
d = c + ((a<b) ? b-a : a-b);
```

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
sad.s32  d,a,b,c;
sad.u32  d,a,b,d;  // running sum
```


---

← [Integer Arithmetic Instructions: mad24](/ptx/instruction-set/integer-arithmetic/mad24) &nbsp; | &nbsp; [Integer Arithmetic Instructions: div](/ptx/instruction-set/integer-arithmetic/div) →
