---
title: "Logic and Shift Instructions: or"
outline: [2, 4]
---

# 9.7.8.2. Logic and Shift Instructions: or {#logic-and-shift-instructions-or}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions-or" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`or`

Biwise OR.

Syntax

``` ptx
or.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

Description

Compute the bit-wise or operation for the bits in `a` and `b`.

Semantics

``` ptx
d = a | b;
```

Notes

The size of the operands must match, but not necessarily the type.

Allowed types include predicate registers.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
or.b32  mask mask,0x00010001
or.pred  p,q,r;
```


---

← [Logic and Shift Instructions: and](/ptx/instruction-set/logic-and-shift/and) &nbsp; | &nbsp; [Logic and Shift Instructions: xor](/ptx/instruction-set/logic-and-shift/xor) →
