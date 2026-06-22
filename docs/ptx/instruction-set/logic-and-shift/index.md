---
title: "Logic and Shift Instructions"
outline: [2, 4]
---

# 9.7.8. Logic and Shift Instructions {#logic-and-shift-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The logic and shift instructions are fundamentally untyped, performing bit-wise operations on
operands of any type, provided the operands are of the same size. This permits bit-wise operations
on floating point values without having to define a union to access the bits. Instructions `and`,
`or`, `xor`, and `not` also operate on predicates.

The logical shift instructions are:

- `and`

- `or`

- `xor`

- `not`

- `cnot`

- `lop3`

- `shf`

- `shl`

- `shr`

**Instructions in this family (each linked to its own page):**

- [9.7.8.1 Logic and Shift Instructions: and](/ptx/instruction-set/logic-and-shift/and)
- [9.7.8.2 Logic and Shift Instructions: or](/ptx/instruction-set/logic-and-shift/or)
- [9.7.8.3 Logic and Shift Instructions: xor](/ptx/instruction-set/logic-and-shift/xor)
- [9.7.8.4 Logic and Shift Instructions: not](/ptx/instruction-set/logic-and-shift/not)
- [9.7.8.5 Logic and Shift Instructions: cnot](/ptx/instruction-set/logic-and-shift/cnot)
- [9.7.8.6 Logic and Shift Instructions: lop3](/ptx/instruction-set/logic-and-shift/lop3)
- [9.7.8.7 Logic and Shift Instructions: shf](/ptx/instruction-set/logic-and-shift/shf)
- [9.7.8.8 Logic and Shift Instructions: shl](/ptx/instruction-set/logic-and-shift/shl)
- [9.7.8.9 Logic and Shift Instructions: shr](/ptx/instruction-set/logic-and-shift/shr)


---

← [Half Precision Comparison Instructions: setp](/ptx/instruction-set/half-precision-comparison/setp) &nbsp; | &nbsp; [Logic and Shift Instructions: and](/ptx/instruction-set/logic-and-shift/and) →
