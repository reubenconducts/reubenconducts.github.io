---
title: "Miscellaneous Instructions: trap"
outline: [2, 4]
---

# 9.7.19.4. Miscellaneous Instructions: trap {#miscellaneous-instructions-trap}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-trap" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`trap`

Perform trap operation.

Syntax

``` ptx
trap;
```

Description

Abort execution and generate an interrupt to the host CPU.

PTX ISA Notes

Introduced in PTX ISA version 1.0.

Target ISA Notes

Supported on all target architectures.

Examples

``` ptx
    trap;
@p  trap;
```


---

← [Miscellaneous Instructions: pmevent](/ptx/instruction-set/miscellaneous/pmevent) &nbsp; | &nbsp; [Miscellaneous Instructions: setmaxnreg](/ptx/instruction-set/miscellaneous/setmaxnreg) →
