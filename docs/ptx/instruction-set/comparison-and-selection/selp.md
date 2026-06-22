---
title: "Comparison and Selection Instructions: selp"
outline: [2, 4]
---

# 9.7.6.3. Comparison and Selection Instructions: selp {#comparison-and-selection-instructions-selp}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#comparison-and-selection-instructions-selp" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`selp`

Select between source operands, based on the value of the predicate source operand.

Syntax

``` ptx
selp.type d, a, b, c;

.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };
```

Description

Conditional selection. If `c` is `True`, `a` is stored in `d`, `b` otherwise. Operands
`d`, `a`, and `b` must be of the same type. Operand `c` is a predicate.

Semantics

``` ptx
d = (c == 1) ? a : b;
```

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

`selp.f64` requires `sm_13` or higher.

Examples

``` ptx
    selp.s32  r0,r,g,p;
@q  selp.f32  f0,t,x,xp;
```


---

← [Comparison and Selection Instructions: setp](/ptx/instruction-set/comparison-and-selection/setp) &nbsp; | &nbsp; [Comparison and Selection Instructions: slct](/ptx/instruction-set/comparison-and-selection/slct) →
