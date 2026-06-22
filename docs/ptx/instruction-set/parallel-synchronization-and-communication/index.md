---
title: "Parallel Synchronization and Communication Instructions"
outline: [2, 4]
---

# 9.7.13. Parallel Synchronization and Communication Instructions {#parallel-synchronization-and-communication-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

These instructions are:

- `bar{.cta}`, `barrier{.cta}`

- `bar.warp.sync`

- `barrier.cluster`

- `membar`

- `atom`

- `red`

- `red.async`

- `vote`

- `match.sync`

- `activemask`

- `redux.sync`

- `griddepcontrol`

- `elect.sync`

- `mbarrier.init`

- `mbarrier.inval`

- `mbarrier.arrive`

- `mbarrier.arrive_drop`

- `mbarrier.test_wait`

- `mbarrier.try_wait`

- `mbarrier.pending_count`

- `cp.async.mbarrier.arrive`

- `tensormap.cp_fenceproxy`

- `clusterlaunchcontrol.try_cancel`

- `clusterlaunchcontrol.query_cancel`

**Instructions in this family (each linked to its own page):**

- [9.7.13.1 Parallel Synchronization and Communication Instructions: bar, barrier](/ptx/instruction-set/parallel-synchronization-and-communication/barrier)
- [9.7.13.2 Parallel Synchronization and Communication Instructions: bar.warp.sync](/ptx/instruction-set/parallel-synchronization-and-communication/bar-warp-sync)
- [9.7.13.3 Parallel Synchronization and Communication Instructions: barrier.cluster](/ptx/instruction-set/parallel-synchronization-and-communication/barrier-cluster)
- [9.7.13.4 Parallel Synchronization and Communication Instructions: membar / fence](/ptx/instruction-set/parallel-synchronization-and-communication/fence)
- [9.7.13.5 Parallel Synchronization and Communication Instructions: atom](/ptx/instruction-set/parallel-synchronization-and-communication/atom)
- [9.7.13.6 Parallel Synchronization and Communication Instructions: red](/ptx/instruction-set/parallel-synchronization-and-communication/red)
- [9.7.13.7 Parallel Synchronization and Communication Instructions: red.async](/ptx/instruction-set/parallel-synchronization-and-communication/red-async)
- [9.7.13.8 Parallel Synchronization and Communication Instructions: vote (deprecated)](/ptx/instruction-set/parallel-synchronization-and-communication/vote)
- [9.7.13.9 Parallel Synchronization and Communication Instructions: vote.sync](/ptx/instruction-set/parallel-synchronization-and-communication/vote-sync)
- [9.7.13.10 Parallel Synchronization and Communication Instructions: match.sync](/ptx/instruction-set/parallel-synchronization-and-communication/match-sync)
- [9.7.13.11 Parallel Synchronization and Communication Instructions: activemask](/ptx/instruction-set/parallel-synchronization-and-communication/activemask)
- [9.7.13.12 Parallel Synchronization and Communication Instructions: redux.sync](/ptx/instruction-set/parallel-synchronization-and-communication/redux-sync)
- [9.7.13.13 Parallel Synchronization and Communication Instructions: griddepcontrol](/ptx/instruction-set/parallel-synchronization-and-communication/griddepcontrol)
- [9.7.13.14 Parallel Synchronization and Communication Instructions: elect.sync](/ptx/instruction-set/parallel-synchronization-and-communication/elect-sync)
- [9.7.13.15 Parallel Synchronization and Communication Instructions: mbarrier](/ptx/instruction-set/parallel-synchronization-and-communication/mbarrier)
- [9.7.13.16 Parallel Synchronization and Communication Instructions: tensormap.cp_fenceproxy](/ptx/instruction-set/parallel-synchronization-and-communication/tensormap-cp-fenceproxy)
- [9.7.13.17 Parallel Synchronization and Communication Instructions: clusterlaunchcontrol.try_cancel](/ptx/instruction-set/parallel-synchronization-and-communication/clusterlaunchcontrol-try-cancel)
- [9.7.13.18 Parallel Synchronization and Communication Instructions: clusterlaunchcontrol.query_cancel](/ptx/instruction-set/parallel-synchronization-and-communication/clusterlaunchcontrol-query-cancel)


---

← [Control Flow Instructions: exit](/ptx/instruction-set/control-flow/exit) &nbsp; | &nbsp; [Parallel Synchronization and Communication Instructions: bar, barrier](/ptx/instruction-set/parallel-synchronization-and-communication/barrier) →
