---
title: "Parallel Synchronization and Communication Instructions: griddepcontrol"
outline: [2, 4]
---

# 9.7.13.13. Parallel Synchronization and Communication Instructions: griddepcontrol {#parallel-synchronization-and-communication-instructions-griddepcontrol}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`griddepcontrol`

Control execution of dependent grids.

Syntax

``` ptx
griddepcontrol.action;

.action   = { .launch_dependents, .wait }
```

Description

The `griddepcontrol` instruction allows the dependent grids and prerequisite grids as defined by
the runtime, to control execution in the following way:

`.launch_dependents` modifier signals that specific dependents the runtime system designated to
react to this instruction can be scheduled as soon as all other CTAs in the grid issue the same
instruction or have completed. The dependent may launch before the completion of the current
grid. There is no guarantee that the dependent will launch before the completion of the current
grid. Repeated invocations of this instruction by threads in the current CTA will have no additional
side effects past that of the first invocation. A *release fence* preceeding a `griddepcontrol.launch_dependents`
in program-order *synchronizes* with the start of a dependent grid if either both grids have the same
[memory synchronization domain](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html)
and the fence scope is `gpu`, or if the fence scope is `sys`.

`.wait` modifier causes the executing thread to wait until all prerequisite grids in flight have
completed and all the memory operations from the prerequisite grids are performed and made visible
to the current grid.

Note

If the prerequisite grid is using `griddepcontrol.launch_dependents`, then the dependent grid
must use `griddepcontrol.wait` to ensure correct functional execution.

PTX ISA Notes

Introduced in PTX ISA version 7.8.

Target ISA Notes

Requires `sm_90` or higher.

Examples

``` ptx
griddepcontrol.launch_dependents;
griddepcontrol.wait;
```


---

← [Parallel Synchronization and Communication Instructions: redux.sync](/ptx/instruction-set/parallel-synchronization-and-communication/redux-sync) &nbsp; | &nbsp; [Parallel Synchronization and Communication Instructions: elect.sync](/ptx/instruction-set/parallel-synchronization-and-communication/elect-sync) →
