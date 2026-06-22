---
title: "Matrix and Data Movement Shape"
outline: [2, 4]
---

# 9.7.16.2. Matrix and Data Movement Shape {#tcgen05-matrix-data-movement-shape}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-data-movement-shape" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

There are two kinds of shapes involved.

1.  Shapes in the data movement operations

2.  Shapes in the MMA operations

## 9.7.16.2.1. Matrix Shape {#tcgen05-matrix-shape}

The matrix multiply and accumulate operations support a limited set of shapes for the operand matrices
`A`, `B` and `D`. The shapes of all three matrix operands are collectively described by the tuple
*MxNxK* where `A` is *MxK* matrix, `B` is a *KxN* matrix, and `D` is a *MxN* matrix.

[Table 39](/ptx/instruction-set/#tcgen05-kind-shapes) shows matrix shapes that are supported for the specified types for the
`tcgen05.mma` operation.



<div v-pre class="ptx-html-table"><table id="tcgen05-kind-shapes">
<caption>
<span>Table 39 </span><span>Various combinations of .kind and shapes</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
<col/>
<col/>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th colspan="6"><p>Various Combinations</p></th>
<th colspan="3" rowspan="2"><p>Shapes Supported</p></th>
</tr>
<tr>
<th><p>.kind::*</p></th>
<th><p>Has .ws</p></th>
<th><p>CTA Group</p></th>
<th><p>Sparsity</p></th>
<th><p>dtype</p></th>
<th><p>atype/btype</p></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="14"><p><code>kind::f16</code></p></td>
<td rowspan="8"><p>No <code>.ws</code></p></td>
<td rowspan="4"><p>1</p></td>
<td rowspan="2"><p>Dense</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td rowspan="4">
<p>64xNxK</p>
<p>128xNxK</p>
</td>
<td rowspan="4"><p>N = {8, 16, 24, … 256} steps of 8</p></td>
<td rowspan="2"><p>K = 16</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="2"><p>Sparse</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td rowspan="2"><p>K = 32</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="4"><p>2</p></td>
<td rowspan="2"><p>Dense</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td rowspan="4">
<p>128xNxK</p>
<p>256xNxK</p>
</td>
<td rowspan="4"><p>N = {16, 32, … 256} steps of 16</p></td>
<td rowspan="2"><p>K = 16</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="2"><p>Sparse</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td rowspan="2"><p>K = 32</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="6"><p><code>.ws</code></p></td>
<td rowspan="4"><p>1</p></td>
<td rowspan="2"><p>Dense</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td rowspan="4">
<p>32xNxK</p>
<p>64xNxK</p>
<p>128xNxK</p>
</td>
<td rowspan="2"><p>N = {64, 128, 256}</p></td>
<td rowspan="2"><p>K = 16</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="2"><p>Sparse</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td rowspan="2"><p>N = {64, 128}</p></td>
<td rowspan="2"><p>K = 32</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td rowspan="2"><p>Either</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code></p></td>
<td colspan="3" rowspan="2"><p>Invalid</p></td>
</tr>
<tr>
<td><p><code>.f32</code></p></td>
<td><p><code>.f16</code>, <code>.bf16</code></p></td>
</tr>
<tr>
<td rowspan="8"><p><code>.kind::tf32</code></p></td>
<td rowspan="4"><p>No <code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="8"><p><code>.f32</code></p></td>
<td rowspan="8"><p><code>.tf32</code></p></td>
<td rowspan="2">
<p>64xNxK</p>
<p>128xNxK</p>
</td>
<td rowspan="2"><p>N = {8, 16, 24, … 256} steps of 8</p></td>
<td><p>K = 8</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 16</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
<td rowspan="2">
<p>128xNxK</p>
<p>256xNxK</p>
</td>
<td rowspan="2"><p>N = {16, 32, … 256} steps of 16</p></td>
<td><p>K = 8</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 16</p></td>
</tr>
<tr>
<td rowspan="4"><p><code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="2"><p>32xNxK
64xNxK
128xNxK</p></td>
<td><p>N = {64, 128, 256}</p></td>
<td><p>K = 8</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>N = {64, 128}</p></td>
<td><p>K = 16</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
<td colspan="3" rowspan="2"><p>Invalid</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
</tr>
<tr>
<td rowspan="8"><p><code>.kind::f8f6f4</code></p></td>
<td rowspan="4"><p>No <code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="8">
<p><code>.f32</code></p>
<p><code>.f16</code></p>
</td>
<td rowspan="8">
<p><code>.e4m3</code>,</p>
<p><code>.e5m2</code>,</p>
<p><code>.e2m3</code>,</p>
<p><code>.e3m2</code>,</p>
<p><code>.e2m1</code></p>
</td>
<td rowspan="2">
<p>64xNxK</p>
<p>128xNxK</p>
</td>
<td rowspan="2"><p>N = {8, 16, … 256} steps of 8</p></td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
<td rowspan="2">
<p>128xNxK</p>
<p>256xNxK</p>
</td>
<td rowspan="2"><p>N = {16, 32, … 256} steps of 16</p></td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="4"><p><code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="2"><p>32xNxK
64xNxK
128xNxK</p></td>
<td><p>N = {64, 128, 256}</p></td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>N = {64, 128}</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
<td colspan="3" rowspan="2"><p>Invalid</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
</tr>
<tr>
<td rowspan="9"><p><code>.kind::mxf8f6f4</code></p></td>
<td rowspan="5"><p>No <code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="9"><p><code>.f32</code></p></td>
<td rowspan="9">
<p><code>.e4m3</code>,</p>
<p><code>.e5m2</code>,</p>
<p><code>.e2m3</code>,</p>
<p><code>.e3m2</code>,</p>
<p><code>.e2m1</code></p>
<p>X</p>
<p>(Scale)</p>
<p><code>.ue8m0</code></p>
</td>
<td rowspan="2"><p>128xNxK</p></td>
<td rowspan="2"><p>N = {8, 16, … 256} steps of 8</p></td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="3"><p>2</p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="2">
<p>128xNxK</p>
<p>256xNxK</p>
</td>
<td rowspan="3"><p>N = {16, 32, … 256} steps of 16</p></td>
<td rowspan="2"><p>K = 32</p></td>
</tr>
<tr></tr>
<tr>
<td><p>Sparse</p></td>
<td><p>256xNxK</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="4"><p><code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td colspan="3" rowspan="4"><p>Invalid</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
</tr>
<tr>
<td rowspan="8"><p><code>.kind::i8</code></p></td>
<td rowspan="4"><p>No <code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="8"><p><code>.s32</code></p></td>
<td rowspan="8"><p><code>.s8</code>, <code>.u8</code></p></td>
<td rowspan="2">
<p>64xNxK</p>
<p>128xNxK</p>
</td>
<td rowspan="2">
<p>N = {8, 16, 24, 32, 48, … 256}</p>
<p>steps of 16 after N &gt; 32</p>
</td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
<td rowspan="2">
<p>128xNxK</p>
<p>256xNxK</p>
</td>
<td rowspan="2"><p>N = {32, 64, … 256} steps of 32</p></td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="4"><p><code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="2"><p>32xNxK
64xNxK
128xNxK</p></td>
<td><p>N = {64, 128, 256}</p></td>
<td><p>K = 32</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>N = {64, 128}</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td rowspan="2"><p>2</p></td>
<td><p>Dense</p></td>
<td colspan="3" rowspan="2"><p>Invalid</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
</tr>
<tr>
<td rowspan="6"><p><code>.kind::mxf4</code></p></td>
<td rowspan="5"><p>No <code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="6"><p><code>.f32</code></p></td>
<td rowspan="6">
<p><code>.e2m1</code></p>
<p>X</p>
<p>(Scale)</p>
<p><code>.ue8m0</code></p>
</td>
<td rowspan="2"><p>128xNxK</p></td>
<td rowspan="2"><p>N = {8, 16, … 256} steps of 8</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 128</p></td>
</tr>
<tr>
<td rowspan="3"><p>2</p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="2"><p>128xNxK
256xNxK
256xNxK<sup>1</sup></p></td>
<td rowspan="3"><p>N = {16, 32, … 256} steps of 16</p></td>
<td rowspan="2">
<p>K = 64,</p>
<p>K<sup>1</sup>
= 96</p>
</td>
</tr>
<tr></tr>
<tr>
<td><p>Sparse</p></td>
<td><p>256xNxK</p></td>
<td><p>K = 128</p></td>
</tr>
<tr>
<td><p><code>.ws</code></p></td>
<td><p>1 / 2</p></td>
<td><p>Either</p></td>
<td colspan="3"><p>Invalid</p></td>
</tr>
<tr>
<td rowspan="6"><p><code>.kind::mxf4nvf4</code></p></td>
<td rowspan="5"><p>No <code>.ws</code></p></td>
<td rowspan="2"><p>1</p></td>
<td><p>Dense</p></td>
<td rowspan="6"><p><code>.f32</code></p></td>
<td rowspan="6">
<p><code>.e2m1</code></p>
<p>X</p>
<p>(Scale)</p>
<p><code>.ue8m0</code>,</p>
<p><code>.ue4m3</code></p>
</td>
<td rowspan="2"><p>128xNxK</p></td>
<td rowspan="2"><p>N = {8, 16, … 256} steps of 8</p></td>
<td><p>K = 64</p></td>
</tr>
<tr>
<td><p>Sparse</p></td>
<td><p>K = 128</p></td>
</tr>
<tr>
<td rowspan="3"><p>2</p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="2"><p>128xNxK
256xNxK
256xNxK<sup>1</sup></p></td>
<td rowspan="3"><p>N = {16, 32, … 256} steps of 16</p></td>
<td rowspan="2">
<p>K = 64,</p>
<p>K<sup>1</sup>
= 96</p>
</td>
</tr>
<tr></tr>
<tr>
<td><p>Sparse</p></td>
<td><p>256xNxK</p></td>
<td><p>K = 128</p></td>
</tr>
<tr>
<td><p><code>.ws</code></p></td>
<td><p>1 / 2</p></td>
<td><p>Either</p></td>
<td colspan="3"><p>Invalid</p></td>
</tr>
</tbody>
</table></div>



### 9.7.16.2.1.1. Target ISA Note {#tcgen05-matrix-shape-target-isa-note}

- K = 96 is only supported for following architecture-specific targets:

  - `sm_103a`.

## 9.7.16.2.2. Specifying Matrix Shape {#tcgen05-specify-matrix-shape}

*M* and *N* can be specified in the [Instruction descriptor](/ptx/instruction-set/tensorcore-5th-generation/matrix-descriptors#tcgen05-instruction-descriptor).

*K* can be specified explicitly if there are multiple values of *K* supported for a given MMA variant.
Otherwise, if *K* can be uniquely determined as per the [Table 39](/ptx/instruction-set/#tcgen05-kind-shapes), then *K* cannot
be explicitly specified.

## 9.7.16.2.3. Data Movement Shape {#tcgen05-data-movement-shape}

The data movement shape indicates the dimension of the data to be moved to or from the
[Tensor Memory](/ptx/instruction-set/tensorcore-5th-generation/tensor-memory#tensor-memory). These shapes are described as a tuple `lane x size` where:

- `lane` indicates the number of rows in the [Tensor Memory](/ptx/instruction-set/tensorcore-5th-generation/tensor-memory#tensor-memory); and

- `size` indicates the amount of data, in units of bits (b), across the columns in the
  [Tensor Memory](/ptx/instruction-set/tensorcore-5th-generation/tensor-memory#tensor-memory).

The following shapes are supported by various tcgen05 operations:



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Shape</p></th>
<th><p>tcgen05.&lt;op&gt;</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>.16x64b</code>, <code>.16x128b</code>,
<code>.16x256b</code>, <code>.16x32bx2</code>, <code>.32x32b</code></p></td>
<td><p><code>.ld</code> / <code>.st</code></p></td>
</tr>
<tr>
<td><p><code>.4x256b</code>, <code>.32x128b</code>, <code>.64x128b</code>,
<code>.128x256b</code>, <code>.128x128b</code></p></td>
<td><p><code>.cp</code></p></td>
</tr>
<tr>
<td><p><code>.31x256b</code> (implicit)</p></td>
<td><p><code>.shift</code></p></td>
</tr>
</tbody>
</table></div>



### 9.7.16.2.3.1. Memory Layout {#tcgen05-memory-layout}

The following shows the layout of the matrix fragments across threads of the warp.

9.7.16.2.3.1.1. [Matrix fragments for shape .32x32b](#tcgen05-matrix-fragments-shape-3232b)

A `tcgen05{.ld,.st}.32x32b` instruction has the following data vector register.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Fragment</p></th>
<th><p>Elements (low to high)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>A vector expression containing <code>.num</code>
number of <code>.b32</code> registers as
mentioned in the
<a href="/ptx/instruction-set/#tcgen05-num-shapes-ld"><span>Table 49</span></a>.</p></td>
<td><p>r0, r1, …</p></td>
</tr>
</tbody>
</table></div>



A warp executing `tcgen05{.ld,.st}.32x32b` will access 32 lanes of the Tensor Memory.
It loads from or stores to each of the lane (32 \* .num)-bits of data as shown in
[Figure 183](/ptx/instruction-set/#tcgen05-mma-fragment-3232b).

![\_images/tcgen05-mma-fragment-3232b.png](/ptx-images/tcgen05-mma-fragment-3232b.png)

Figure 183 Matrix Fragment for shape .32x32b

9.7.16.2.3.1.2. [Matrix fragments for shape .16x64b](#tcgen05-matrix-fragments-shape-6464b)

A `tcgen05{.ld,.st}.16x64b` instruction has the following data vector register.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Fragment</p></th>
<th><p>Elements (low to high)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>A vector expression containing <code>.num</code>
number of <code>.b32</code> registers as
mentioned in the
<a href="/ptx/instruction-set/#tcgen05-num-shapes-ld"><span>Table 49</span></a>.</p></td>
<td><p>r0, r1, …</p></td>
</tr>
</tbody>
</table></div>



A warp executing `tcgen05{.ld,.st}.16x64b` will access 16 lanes of the Tensor Memory.
It loads from or stores to each of the lane (64 \* .num)-bits of data as shown in
[Figure 184](/ptx/instruction-set/#tcgen05-mma-fragment-1664b).

![\_images/tcgen05-mma-fragment-1664b.png](/ptx-images/tcgen05-mma-fragment-1664b.png)

Figure 184 Matrix Fragment for shape .16x64b

9.7.16.2.3.1.3. [Matrix fragments for shape .16x128b](#tcgen05-matrix-fragments-shape-16128b)

A `tcgen05{.ld,.st}.16x128b` instruction has the following data vector register.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Fragment</p></th>
<th><p>Elements (low to high)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>A vector expression containing <code>.num</code>
number of <code>.b32</code> registers as
mentioned in the
<a href="/ptx/instruction-set/#tcgen05-num-shapes-ld"><span>Table 49</span></a>.</p></td>
<td><p>r0, r1, …</p></td>
</tr>
</tbody>
</table></div>



A warp executing `tcgen05{.ld,.st}.16x128b` will access 16 lanes of the Tensor Memory.
It loads from or stores to each of the lane (128 \* .num)-bits of data as shown in
[Figure 185](/ptx/instruction-set/#tcgen05-mma-fragment-16128b).

![\_images/tcgen05-mma-fragment-16128b.png](/ptx-images/tcgen05-mma-fragment-16128b.png)

Figure 185 Matrix Fragment for shape .16x128b

9.7.16.2.3.1.4. [Matrix fragments for shape .16x256b](#tcgen05-matrix-fragments-shape-16256b)

A `tcgen05{.ld,.st}.16x256b` instruction has the following data vector register.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Fragment</p></th>
<th><p>Elements (low to high)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>A vector expression containing <code>.num</code>
number of <code>.b32</code> registers as
mentioned in the
<a href="/ptx/instruction-set/#tcgen05-num-shapes-ld"><span>Table 49</span></a>.</p></td>
<td><p>r0, r1, r2, r3, …</p></td>
</tr>
</tbody>
</table></div>



A warp executing `tcgen05{.ld,.st}.16x256b` will access 16 lanes of the Tensor Memory.
It loads from or stores to each of the lane (256 \* .num)-bits of data as shown in
[Figure 186](/ptx/instruction-set/#tcgen05-mma-fragment-16256b).

![\_images/tcgen05-mma-fragment-16256b.png](/ptx-images/tcgen05-mma-fragment-16256b.png)

Figure 186 Matrix Fragment for shape .16x256b

9.7.16.2.3.1.5. [Matrix fragments for shape .16x32bx2](#tcgen05-matrix-fragments-shape-1632b2)

A `tcgen05{.ld,.st}.16x32bx2` instruction has the following data vector register.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Fragment</p></th>
<th><p>Elements (low to high)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>A vector expression containing <code>.num</code>
number of <code>.b32</code> registers as
mentioned in the
<a href="/ptx/instruction-set/#tcgen05-num-shapes-ld"><span>Table 49</span></a>.</p></td>
<td><p>r0, r1, …</p></td>
</tr>
</tbody>
</table></div>



A warp executing `tcgen05{.ld,.st}.16x32bx2` will access 16 lanes of the Tensor Memory.
It loads from or stores to each of the lane (32 \* .num)-bits of data as shown in
[Figure 187](/ptx/instruction-set/#tcgen05-mma-fragment-1632b2).

![\_images/tcgen05-mma-fragment-1632b2.png](/ptx-images/tcgen05-mma-fragment-1632b2.png)

Figure 187 Matrix Fragment for shape .16x32bx2


---

← [Tensor Memory](/ptx/instruction-set/tensorcore-5th-generation/tensor-memory) &nbsp; | &nbsp; [Major-ness supported by Strides](/ptx/instruction-set/tensorcore-5th-generation/major-ness-supported-by-strides) →
