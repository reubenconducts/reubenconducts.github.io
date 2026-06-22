---
title: "Parallel Synchronization and Communication Instructions: activemask"
outline: [2, 4]
---

# 9.7.13.11. Parallel Synchronization and Communication Instructions: activemask {#parallel-synchronization-and-communication-instructions-activemask}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-activemask" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`activemask`

Queries the active threads within a warp.

Syntax

``` ptx
activemask.b32 d;
```

Description

`activemask` queries predicated-on active threads from the executing warp and sets the destination
`d` with 32-bit integer mask where bit position in the mask corresponds to the thread’s
`laneid`.

Destination `d` is a 32-bit destination register.

An active thread will contribute 1 for its entry in the result and exited or inactive or
predicated-off thread will contribute 0 for its entry in the result.

PTX ISA Notes

Introduced in PTX ISA version 6.2.

Target ISA Notes

Requires `sm_30` or higher.

Examples

``` ptx
activemask.b32  %r1;
```


---

← [Parallel Synchronization and Communication Instructions: match.sync](/ptx/instruction-set/parallel-synchronization-and-communication/match-sync) &nbsp; | &nbsp; [Parallel Synchronization and Communication Instructions: redux.sync](/ptx/instruction-set/parallel-synchronization-and-communication/redux-sync) →
