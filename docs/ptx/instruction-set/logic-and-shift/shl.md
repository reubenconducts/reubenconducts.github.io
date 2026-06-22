---
title: "Logic and Shift Instructions: shl"
outline: [2, 4]
---

# 9.7.8.8. Logic and Shift Instructions: shl {#logic-and-shift-instructions-shl}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions-shl" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`shl`

Shift bits left, zero-fill on right.

Syntax

``` ptx
shl.type d, a, b;

.type = { .b16, .b32, .b64 };
```

Description

Shift `a` left by the amount specified by unsigned 32-bit value in `b`.

Semantics

``` ptx
d = a << b;
```

Notes

Shift amounts greater than the register width *N* are clamped to *N*.

The sizes of the destination and first source operand must match, but not necessarily the type. The
`b` operand must be a 32-bit value, regardless of the instruction type.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Example

``` ptx
shl.b32  q,a,2;
```


---

← [Logic and Shift Instructions: shf](/ptx/instruction-set/logic-and-shift/shf) &nbsp; | &nbsp; [Logic and Shift Instructions: shr](/ptx/instruction-set/logic-and-shift/shr) →
