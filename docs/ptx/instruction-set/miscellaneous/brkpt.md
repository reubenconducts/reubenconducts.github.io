---
title: "Miscellaneous Instructions: brkpt"
outline: [2, 4]
---

# 9.7.19.1. Miscellaneous Instructions: brkpt {#miscellaneous-instructions-brkpt}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-brkpt" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`brkpt`

Breakpoint.

Syntax

``` ptx
brkpt;
```

Description

Suspends execution.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

`brkpt` requires `sm_11` or higher.

Examples

``` ptx
    brkpt;
@p  brkpt;
```


---

← [Miscellaneous Instructions](/ptx/instruction-set/miscellaneous/) &nbsp; | &nbsp; [Miscellaneous Instructions: nanosleep](/ptx/instruction-set/miscellaneous/nanosleep) →
