---
title: "Tensor Memory"
outline: [2, 4]
---

# 9.7.16.1. Tensor Memory {#tensor-memory}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The 5^(th) generation TensorCore has dedicated on-chip memory that is specialized for use by
TensorCore operations. This Tensor Memory is organized as a two-dimensional matrix where
the horizontal rows are called lanes and the vertical columns are called columns.

On architecture `sm_100a`/`sm_100f`, the 5^(th) generation TensorCore’s Tensor Memory has a
two-dimensional structure of 512 columns and 128 rows per CTA, with each cell being 32-bits in size.

Restrictions on threads accessing the Tensor Memory via the load and store operations
are specified in [Access restrictions](/ptx/instruction-set/tensorcore-5th-generation/tensor-memory-and-register-load-store-instructions#tcgen05-tensor-memory-ld-st-access-restrictions).

## 9.7.16.1.1. Tensor Memory Addressing {#tensor-memory-addressing}

Tensor Memory addresses are 32-bit wide and specify two components.

1.  Lane index

2.  Column index

The layout is as follows:

> |            |              |
> |------------|--------------|
> | 31 16      | 15 0         |
> | Lane index | Column index |

[Figure 182](/ptx/instruction-set/#tensor-memory-layout) shows the view of the Tensor Memory Layout within CTA.

![\_images/tensor-memory-layout.png](/ptx-images/tensor-memory-layout.png)

Figure 182 Tensor Memory Layout and Addressing

## 9.7.16.1.2. Tensor Memory Allocation {#tensor-memory-allocation}

The Tensor Memory is dynamically allocated. The Tensor Memory must be allocated by a single
warp in a CTA using the
[Tensor Memory Allocation and Management Instructions](/ptx/instruction-set/tensorcore-5th-generation/tensor-memory-allocation-and-management-instructions#tcgen05-memory-alloc-manage-instructions).

The allocation and deallocation of [Tensor Memory](#tensor-memory) is performed in terms of
columns. The unit of allocation is 32 columns and the number of columns being allocated must be
a power of 2. When a column is allocated, all 128 lanes of the column are allocated.

All of the Tensor Memory that was allocated in a kernel, must be explicitly deallocated
before the kernel exits.


---

← [TensorCore 5th Generation Family Instructions](/ptx/instruction-set/tensorcore-5th-generation/) &nbsp; | &nbsp; [Matrix and Data Movement Shape](/ptx/instruction-set/tensorcore-5th-generation/matrix-and-data-movement-shape) →
