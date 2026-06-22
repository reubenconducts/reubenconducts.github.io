---
title: "Control Flow Instructions: exit"
outline: [2, 4]
---

# 9.7.12.7. Control Flow Instructions: exit {#control-flow-instructions-exit}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#control-flow-instructions-exit" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`exit`

Terminate a thread.

Syntax

``` ptx
exit;
```

Description

Ends execution of a thread.

Barriers exclusively waiting on arrivals from exited threads are always released.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
    exit;
@p  exit;
```


---

← [Control Flow Instructions: ret](/ptx/instruction-set/control-flow/ret) &nbsp; | &nbsp; [Parallel Synchronization and Communication Instructions](/ptx/instruction-set/parallel-synchronization-and-communication/) →
