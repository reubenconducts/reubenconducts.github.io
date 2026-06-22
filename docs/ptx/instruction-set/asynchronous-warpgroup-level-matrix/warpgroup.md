---
title: "Warpgroup"
outline: [2, 4]
---

# 9.7.15.1. Warpgroup {#asynchronous-warpgroup-level-matrix-instructions-warpgroup}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-warpgroup" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

A warpgroup is a set of four contiguous warps such that the *warp-rank* of the first warp is a
multiple of 4.

warp-rank of a warp is defined as:

``` ptx
(%tid.x + %tid.y * %ntid.x  + %tid.z * %ntid.x * %ntid.y) / 32
```


---

← [Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/) &nbsp; | &nbsp; [Matrix Shape](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/matrix-shape) →
