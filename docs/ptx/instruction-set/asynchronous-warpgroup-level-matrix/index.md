---
title: "Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions"
outline: [2, 4]
---

# 9.7.15. Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions {#asynchronous-warpgroup-level-matrix-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The warpgroup level matrix multiply and accumulate operation has either of the following forms,
where matrix `D` is called accumulator:

- `D = A * B + D`

- `D = A * B`, where the input from accumulator D is disabled.

The `wgmma` instructions perform warpgroup level matrix multiply-and-accumulate operation by
having all threads in a warpgroup collectively perform the following actions:

1.  Load matrices A, B and D into registers or into shared memory.

2.  Perform the following `fence` operations:

    - `wgmma.fence` operations to indicate that the register/shared-memory across the warpgroup
      have been written into.

    - `fence.proxy.async` operation to make the generic proxy operations visible to the async
      proxy.

3.  Issue the asynchronous matrix multiply and accumulate operations using the `wgmma.mma_async`
    operation on the input matrices. The `wgmma.mma_async` operation is performed in the async
    proxy.

4.  Create a wgmma-group and commit all the prior outstanding `wgmma.mma_async` operations into the
    group, by using `wgmma.commit_group` operation.

5.  Wait for the completion of the required wgmma-group.

6.  Once the wgmma-group completes, all the `wgmma.mma_async` operations have been performed and
    completed.

**Instructions in this family (each linked to its own page):**

- [9.7.15.1 Warpgroup](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/warpgroup)
- [9.7.15.2 Matrix Shape](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/matrix-shape)
- [9.7.15.3 Matrix Data-types](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/matrix-data-types)
- [9.7.15.4 Async Proxy](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/async-proxy)
- [9.7.15.5 Asynchronous Warpgroup Level Matrix Multiply-Accumulate Operation using wgmma.mma_async instruction](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/wgmma-mma-async)
- [9.7.15.6 Asynchronous Warpgroup Level Multiply-and-Accumulate Operation using wgmma.mma_async.sp instruction](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/wgmma-mma-async-sp)
- [9.7.15.7 Asynchronous wgmma Proxy Operations](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/wgmma)


---

← [Matrix multiply-accumulate operation using mma.sp instruction with sparse matrix A](/ptx/instruction-set/warp-level-matrix/mma-sp) &nbsp; | &nbsp; [Warpgroup](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/warpgroup) →
