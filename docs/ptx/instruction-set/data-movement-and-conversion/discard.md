---
title: "Data Movement and Conversion Instructions: discard"
outline: [2, 4]
---

# 9.7.9.17. Data Movement and Conversion Instructions: discard {#data-movement-and-conversion-instructions-discard}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-discard" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`discard`

Discard the data at the specified address range and cache level.

Syntax

``` ptx
discard{.global}.level  [a], size;

.level = { .L2 };
```

Description

Semantically, this behaves like a weak write of an *unstable indeterminate value*:
reads of memory locations with *unstable indeterminate values* may return different
bit patterns each time until the memory is overwritten.
This operation *hints* to the implementation that data in the specified cache `.level`
can be destructively discarded without writing it back to memory.

The operand `size` is an integer constant that specifies the length in bytes of the
address range `[a, a + size)` to write *unstable indeterminate values* into.
The only supported value for the `size` operand is `128`.

If no state space is specified then [Generic Addressing](/ptx/instruction-operands#generic-addressing) is used.
If the specified address does not fall within the address window of `.global` state space
then the behavior is undefined.

Supported addressing modes for address operand `a` are described in [Addresses as Operands](/ptx/instruction-operands#addresses-as-operands).
`a` must be aligned to 128 bytes.

PTX ISA Notes

Introduced in PTX ISA version 7.4.

Target ISA Notes

Requires `sm_80` or higher.

Examples

``` ptx
discard.global.L2 [ptr], 128;
ld.weak.u32 r0, [ptr];
ld.weak.u32 r1, [ptr];
// The values in r0 and r1 may differ!
```


---

← [Data Movement and Conversion Instructions: applypriority](/ptx/instruction-set/data-movement-and-conversion/applypriority) &nbsp; | &nbsp; [Data Movement and Conversion Instructions: createpolicy](/ptx/instruction-set/data-movement-and-conversion/createpolicy) →
