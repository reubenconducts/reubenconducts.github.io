---
title: "Control Flow Instructions: {}"
outline: [2, 4]
---

# 9.7.12.1. Control Flow Instructions: {} {#control-flow-instructions-curly-braces}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#control-flow-instructions-curly-braces" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`{}`

Instruction grouping.

Syntax

``` ptx
{ instructionList }
```

Description

The curly braces create a group of instructions, used primarily for defining a function body. The
curly braces also provide a mechanism for determining the scope of a variable: any variable declared
within a scope is not available outside the scope.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
{ add.s32  a,b,c; mov.s32  d,a; }
```


---

← [Control Flow Instructions](/ptx/instruction-set/control-flow/) &nbsp; | &nbsp; [Control Flow Instructions: @](/ptx/instruction-set/control-flow/control-flow-instructions-at) →
