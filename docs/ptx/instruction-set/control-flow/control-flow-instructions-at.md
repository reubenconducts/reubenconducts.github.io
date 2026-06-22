---
title: "Control Flow Instructions: @"
outline: [2, 4]
---

# 9.7.12.2. Control Flow Instructions: @ {#control-flow-instructions-at}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#control-flow-instructions-at" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`@`

Predicated execution.

Syntax

``` ptx
@{!}p    instruction;
```

Description

Execute an instruction or instruction block for threads that have the guard predicate
`True`. Threads with a `False` guard predicate do nothing.

Semantics

If `{!}p` then instruction

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
    setp.eq.f32  p,y,0;     // is y zero?
@!p div.f32      ratio,x,y  // avoid division by zero

@q  bra L23;                // conditional branch
```


---

← [Control Flow Instructions: {}](/ptx/instruction-set/control-flow/control-flow-instructions-curly-braces) &nbsp; | &nbsp; [Control Flow Instructions: bra](/ptx/instruction-set/control-flow/bra) →
