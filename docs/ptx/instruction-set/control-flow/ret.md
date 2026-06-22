---
title: "Control Flow Instructions: ret"
outline: [2, 4]
---

# 9.7.12.6. Control Flow Instructions: ret {#control-flow-instructions-ret}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#control-flow-instructions-ret" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`ret`

Return from function to instruction after call.

Syntax

``` ptx
ret{.uni};
```

Description

Return execution to caller’s environment. A divergent return suspends threads until all threads are
ready to return to the caller. This allows multiple divergent `ret` instructions.

A `ret` is assumed to be divergent unless the `.uni` suffix is present, indicating that the
return is guaranteed to be non-divergent.

Any values returned from a function should be moved into the return parameter variables prior to
executing the `ret` instruction.

A return instruction executed in a top-level entry routine will terminate thread execution.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
    ret;
@p  ret;
```


---

← [Control Flow Instructions: call](/ptx/instruction-set/control-flow/call) &nbsp; | &nbsp; [Control Flow Instructions: exit](/ptx/instruction-set/control-flow/exit) →
