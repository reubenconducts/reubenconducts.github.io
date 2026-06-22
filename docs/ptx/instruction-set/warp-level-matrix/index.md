---
title: "Warp Level Matrix Multiply-Accumulate Instructions"
outline: [2, 4]
---

# 9.7.14. Warp Level Matrix Multiply-Accumulate Instructions {#warp-level-matrix-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The matrix multiply and accumulate operation has the following form:

``` ptx
D = A * B + C
```

where `D` and `C` are called accumulators and may refer to the same matrix.

PTX provides two ways to perform matrix multiply-and-accumulate computation:

- Using `wmma` instructions:

  - This warp-level computation is performed collectively by all threads in the warp as follows:

    - Load matrices A, B and C from memory into registers using the `wmma.load` operation. When
      the operation completes, the destination registers in each thread hold a fragment of the
      loaded matrix.

    - Perform the matrix multiply and accumulate operation using the `wmma.mma` operation on the
      loaded matrices. When the operation completes, the destination registers in each thread hold
      a fragment of the result matrix returned by the `wmma.mma` operation.

    - Store result Matrix D back to memory using the `wmma.store` operation. Alternately, result
      matrix D can also be used as argument C for a subsequent `wmma.mma` operation.

    The `wmma.load` and `wmma.store` instructions implicitly handle the organization of matrix
    elements when loading the input matrices from memory for the `wmma.mma` operation and when
    storing the result back to memory.

- Using `mma` instruction:

  - Similar to `wmma`, `mma` also requires computation to be performed collectively by all
    threads in the warp however distribution of matrix elements across different threads in warp
    needs to be done explicitly before invoking the `mma` operation. The `mma` instruction
    supports both dense as well as sparse matrix A. The sparse variant can be used when A is a
    structured sparse matrix as described in [Sparse matrix storage](/ptx/instruction-set/warp-level-matrix/mma-sp#warp-level-sparse-matrix-storage).

**Instructions in this family (each linked to its own page):**

- [9.7.14.1 Matrix Shape](/ptx/instruction-set/warp-level-matrix/matrix-shape)
- [9.7.14.2 Matrix Data-types](/ptx/instruction-set/warp-level-matrix/matrix-data-types)
- [9.7.14.3 Block Scaling for mma.sync](/ptx/instruction-set/warp-level-matrix/mma-sync)
- [9.7.14.4 Matrix multiply-accumulate operation using wmma instructions](/ptx/instruction-set/warp-level-matrix/wmma)
- [9.7.14.5 Matrix multiply-accumulate operation using mma instruction](/ptx/instruction-set/warp-level-matrix/mma)
- [9.7.14.6 Matrix multiply-accumulate operation using mma.sp instruction with sparse matrix A](/ptx/instruction-set/warp-level-matrix/mma-sp)


---

← [Parallel Synchronization and Communication Instructions: clusterlaunchcontrol.query_cancel](/ptx/instruction-set/parallel-synchronization-and-communication/clusterlaunchcontrol-query-cancel) &nbsp; | &nbsp; [Matrix Shape](/ptx/instruction-set/warp-level-matrix/matrix-shape) →
