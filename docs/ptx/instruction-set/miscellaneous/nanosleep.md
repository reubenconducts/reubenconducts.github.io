---
title: "Miscellaneous Instructions: nanosleep"
outline: [2, 4]
---

# 9.7.19.2. Miscellaneous Instructions: nanosleep {#miscellaneous-instructions-nanosleep}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-nanosleep" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`nanosleep`

Suspend the thread for an approximate delay given in nanoseconds.

Syntax

``` ptx
nanosleep.u32 t;
```

Description

Suspends the thread for a sleep duration approximately close to the delay `t`, specified in
nanoseconds. `t` may be a register or an immediate value.

The sleep duration is approximated, but guaranteed to be in the interval `[0, 2*t]`. The maximum
sleep duration is 1 millisecond. The implementation may reduce the sleep duration for individual
threads within a warp such that all sleeping threads in the warp wake up together.

PTX ISA Notes

`nanosleep` introduced in PTX ISA 6.3.

Target ISA Notes

`nanosleep` requires `sm_70` or higher.

Examples

``` ptx
.reg .b32 r;
.reg .pred p;

nanosleep.u32 r;
nanosleep.u32 42;
@p nanosleep.u32 r;
```


---

← [Miscellaneous Instructions: brkpt](/ptx/instruction-set/miscellaneous/brkpt) &nbsp; | &nbsp; [Miscellaneous Instructions: pmevent](/ptx/instruction-set/miscellaneous/pmevent) →
