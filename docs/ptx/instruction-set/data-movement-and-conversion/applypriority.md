---
title: "Data Movement and Conversion Instructions: applypriority"
outline: [2, 4]
---

# 9.7.9.16. Data Movement and Conversion Instructions: applypriority {#data-movement-and-conversion-instructions-applypriority}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-applypriority" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`applypriority`

Apply the cache eviction priority to the specified address in the specified cache level.

Syntax

``` ptx
applypriority{.global}.level::eviction_priority  [a], size;

.level::eviction_priority = { .L2::evict_normal };
```

Description

The `applypriority` instruction applies the cache eviction priority specified by the
`.level::eviction_priority` qualifier to the address range `[a..a+size)` in the specified cache
level.

If no state space is specified then [Generic Addressing](/ptx/instruction-operands#generic-addressing) is
used. If the specified address does not fall within the address window of `.global` state space
then the behavior is undefined.

The operand `size` is an integer constant that specifies the amount of data, in bytes, in the
specified cache level on which the priority is to be applied. The only supported value for the
`size` operand is 128.

Supported addressing modes for operand `a` are described in [Addresses as Operands](/ptx/instruction-operands#addresses-as-operands).
`a` must be aligned to 128 bytes.

PTX ISA Notes

Introduced in PTX ISA version 7.4.

Target ISA Notes

Requires `sm_80` or higher.

Examples

``` ptx
applypriority.global.L2::evict_normal [ptr], 128;
```


---

← [Data Movement and Conversion Instructions: prefetch, prefetchu](/ptx/instruction-set/data-movement-and-conversion/prefetchu) &nbsp; | &nbsp; [Data Movement and Conversion Instructions: discard](/ptx/instruction-set/data-movement-and-conversion/discard) →
