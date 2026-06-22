---
title: "Logic and Shift Instructions: cnot"
outline: [2, 4]
---

# 9.7.8.5. Logic and Shift Instructions: cnot {#logic-and-shift-instructions-cnot}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions-cnot" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`cnot`

C/C++ style logical negation.

Syntax

``` ptx
cnot.type d, a;

.type = { .b16, .b32, .b64 };
```

Description

Compute the logical negation using C/C++ semantics.

Semantics

``` ptx
d = (a==0) ? 1 : 0;
```

Notes

The size of the operands must match, but not necessarily the type.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
cnot.b32 d,a;
```


---

← [Logic and Shift Instructions: not](/ptx/instruction-set/logic-and-shift/not) &nbsp; | &nbsp; [Logic and Shift Instructions: lop3](/ptx/instruction-set/logic-and-shift/lop3) →
