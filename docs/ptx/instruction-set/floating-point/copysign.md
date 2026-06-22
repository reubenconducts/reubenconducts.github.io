---
title: "Floating Point Instructions: copysign"
outline: [2, 4]
---

# 9.7.3.2. Floating Point Instructions: copysign {#floating-point-instructions-copysign}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-copysign" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`copysign`

Copy sign of one input to another.

Syntax

``` ptx
copysign.type  d, a, b;

.type = { .f32, .f64 };
```

Description

Copy sign bit of `a` into value of `b`, and return the result as `d`.

PTX ISA Notes

Introduced in PTX ISA version 2.0.

Target ISA Notes

Requires `sm_20` or higher.

Examples

``` ptx
copysign.f32  x, y, z;
copysign.f64  A, B, C;
```


---

← [Floating Point Instructions: testp](/ptx/instruction-set/floating-point/testp) &nbsp; | &nbsp; [Floating Point Instructions: add](/ptx/instruction-set/floating-point/add) →
