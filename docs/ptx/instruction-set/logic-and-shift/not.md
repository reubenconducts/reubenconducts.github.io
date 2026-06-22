---
title: "Logic and Shift Instructions: not"
outline: [2, 4]
---

# 9.7.8.4. Logic and Shift Instructions: not {#logic-and-shift-instructions-not}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions-not" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`not`

Bitwise negation; one’s complement.

Syntax

``` ptx
not.type d, a;

.type = { .pred, .b16, .b32, .b64 };
```

Description

Invert the bits in `a`.

Semantics

``` ptx
d = ~a;
```

Notes

The size of the operands must match, but not necessarily the type.

Allowed types include predicates.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
not.b32  mask,mask;
not.pred  p,q;
```


---

← [Logic and Shift Instructions: xor](/ptx/instruction-set/logic-and-shift/xor) &nbsp; | &nbsp; [Logic and Shift Instructions: cnot](/ptx/instruction-set/logic-and-shift/cnot) →
