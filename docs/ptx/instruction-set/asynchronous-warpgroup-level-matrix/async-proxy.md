---
title: "Async Proxy"
outline: [2, 4]
---

# 9.7.15.4. Async Proxy {#asynchronous-warpgroup-level-matrix-async-proxy}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The `wgmma.mma_async` operations are performed in the asynchronous proxy (or async proxy).

Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async
proxy, `fence.proxy.async` should be used to synchronize memory between generic proxy and the
async proxy.

The completion of a `wgmma.mma_async` operation is followed by an implicit generic-async proxy
fence. So the result of the asynchronous operation is made visible to the generic proxy as soon as
its completion is observed. `wgmma.commit_group` and `wgmma.wait_group` operations must be used
to wait for the completion of the `wgmma.mma_async` instructions.


---

← [Matrix Data-types](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/matrix-data-types) &nbsp; | &nbsp; [Asynchronous Warpgroup Level Matrix Multiply-Accumulate Operation using wgmma.mma_async instruction](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/wgmma-mma-async) →
