---
title: "Matrix Shape"
outline: [2, 4]
---

# 9.7.14.1. Matrix Shape {#warp-level-matrix-shape}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-shape" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The matrix multiply and accumulate operations support a limited set of shapes for the operand
matrices A, B and C. The shapes of all three matrix operands are collectively described by the tuple
`MxNxK`, where A is an `MxK` matrix, B is a `KxN` matrix, while C and D are `MxN` matrices.

The following matrix shapes are supported for the specified types:



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Instruction</p></th>
<th><p>Scale</p></th>
<th><p>Sparsity</p></th>
<th><p>Multiplicand Data-type</p></th>
<th><p>Shape</p></th>
<th><p>PTX ISA version</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>wmma</code></p></td>
<td rowspan="6"><p>NA</p></td>
<td><p>Dense</p></td>
<td><p>Floating-point - <code>.f16</code></p></td>
<td><p><code>.m16n16k16</code>, <code>.m8n32k16</code>,
and <code>.m32n8k16</code></p></td>
<td><p>PTX ISA version 6.0</p></td>
</tr>
<tr>
<td><p><code>wmma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.bf16</code></p></td>
<td><p><code>.m16n16k16</code>, <code>.m8n32k16</code>,
and <code>.m32n8k16</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>wmma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.tf32</code></p></td>
<td><p><code>.m16n16k8</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>wmma</code></p></td>
<td><p>Dense</p></td>
<td><p>Integer - <code>.u8</code>/<code>.s8</code></p></td>
<td><p><code>.m16n16k16</code>, <code>.m8n32k16</code>,
and <code>.m32n8k16</code></p></td>
<td><p>PTX ISA version 6.3</p></td>
</tr>
<tr>
<td><p><code>wmma</code></p></td>
<td><p>Dense</p></td>
<td><p>Sub-byte integer - <code>.u4</code>/<code>.s4</code></p></td>
<td><p><code>.m8n8k32</code></p></td>
<td><p>PTX ISA version 6.3</p></td>
</tr>
<tr>
<td><p><code>wmma</code></p></td>
<td><p>Dense</p></td>
<td><p>Single-bit - <code>.b1</code></p></td>
<td><p><code>.m8n8k128</code></p></td>
<td><p>PTX ISA version 6.3</p></td>
</tr>
<tr>
<td rowspan="2"><p><code>mma</code></p></td>
<td rowspan="15"><p>NA</p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="2"><p>Floating-point - <code>.f64</code></p></td>
<td><p><code>.m8n8k4</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>.m16n8k4</code>, <code>.m16n8k8</code>,
and <code>.m16n8k16</code></p></td>
<td><p>PTX ISA version 7.8</p></td>
</tr>
<tr>
<td rowspan="3"><p><code>mma</code></p></td>
<td rowspan="3"><p>Dense</p></td>
<td rowspan="3"><p>Floating-point - <code>.f16</code></p></td>
<td><p><code>.m8n8k4</code></p></td>
<td><p>PTX ISA version 6.4</p></td>
</tr>
<tr>
<td><p><code>.m16n8k8</code></p></td>
<td><p>PTX ISA version 6.5</p></td>
</tr>
<tr>
<td><p><code>.m16n8k16</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.bf16</code></p></td>
<td><p><code>.m16n8k8</code> and <code>.m16n8k16</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.tf32</code></p></td>
<td><p><code>.m16n8k4</code> and <code>.m16n8k8</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td rowspan="2"><p><code>mma</code></p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="2"><p>Integer - <code>.u8</code>/<code>.s8</code></p></td>
<td><p><code>.m8n8k16</code></p></td>
<td><p>PTX ISA version 6.5</p></td>
</tr>
<tr>
<td><p><code>.m16n8k16</code> and <code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td rowspan="2"><p><code>mma</code></p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="2"><p>Sub-byte integer - <code>.u4</code>/<code>.s4</code></p></td>
<td><p><code>.m8n8k32</code></p></td>
<td><p>PTX ISA version 6.5</p></td>
</tr>
<tr>
<td><p><code>.m16n8k32</code> and <code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Single-bit - <code>.b1</code></p></td>
<td><p><code>.m8n8k128</code>, <code>.m16n8k128</code>,
and <code>.m16n8k256</code></p></td>
<td><p>PTX ISA version 7.0</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.e4m3</code>
/ <code>.e5m2</code></p></td>
<td><p><code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 8.4</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.e4m3</code>
/ <code>.e5m2</code></p></td>
<td><p><code>.m16n8k16</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.e3m2</code>
/ <code>.e2m3</code>/<code>.e2m1</code></p></td>
<td><p><code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td rowspan="2"><p>Yes</p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.e4m3</code>
/ <code>.e5m2</code>/<code>.e3m2</code>/<code>.e2m3</code>/<code>.e2m1</code>
X
(Scale)
<code>.ue8m0</code></p></td>
<td><p><code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Dense</p></td>
<td><p>Alternate floating-point format - <code>.e2m1</code>
X
(Scale)
<code>.ue8m0</code>/<code>.ue4m3</code></p></td>
<td><p><code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td rowspan="13"><p>NA</p></td>
<td><p>Sparse</p></td>
<td><p>Floating-point - <code>.f16</code></p></td>
<td><p><code>.m16n8k16</code> and <code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 7.1</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse</p></td>
<td><p>Alternate floating-point format - <code>.bf16</code></p></td>
<td><p><code>.m16n8k16</code> and <code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 7.1</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse</p></td>
<td><p>Alternate floating-point format - <code>.tf32</code></p></td>
<td><p><code>.m16n8k8</code> and <code>.m16n8k16</code></p></td>
<td><p>PTX ISA version 7.1</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse</p></td>
<td><p>Integer - <code>.u8</code>/<code>.s8</code></p></td>
<td><p><code>.m16n8k32</code> and <code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 7.1</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse</p></td>
<td><p>Sub-byte integer - <code>.u4</code>/<code>.s4</code></p></td>
<td><p><code>.m16n8k64</code> and
<code>.m16n8k128</code></p></td>
<td><p>PTX ISA version 7.1</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse</p></td>
<td><p>Alternate floating-point format - <code>.e4m3</code>
/ <code>.e5m2</code></p></td>
<td><p><code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 8.4</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Floating-point - <code>.f16</code></p></td>
<td><p><code>.m16n8k16</code> and <code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 8.5</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Alternate floating-point format - <code>.bf16</code></p></td>
<td><p><code>.m16n8k16</code> and <code>.m16n8k32</code></p></td>
<td><p>PTX ISA version 8.5</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Alternate floating-point format - <code>.tf32</code></p></td>
<td><p><code>.m16n8k8</code> and <code>.m16n8k16</code></p></td>
<td><p>PTX ISA version 8.5</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Integer - <code>.u8</code>/<code>.s8</code></p></td>
<td><p><code>.m16n8k32</code> and <code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 8.5</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Sub-byte integer - <code>.u4</code>/<code>.s4</code></p></td>
<td><p><code>.m16n8k64</code> and
<code>.m16n8k128</code></p></td>
<td><p>PTX ISA version 8.5</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Alternate floating-point format - <code>.e4m3</code>
/ <code>.e5m2</code></p></td>
<td><p><code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 8.5</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Alternate floating-point format - <code>.e3m2</code>
/ <code>.e2m3</code>/<code>.e2m1</code></p></td>
<td><p><code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td rowspan="2"><p>Yes</p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Alternate floating-point format - <code>.e4m3</code>
/ <code>.e5m2</code>/<code>.e3m2</code>/<code>.e2m3</code>/<code>.e2m1</code>
X
(Scale)
<code>.ue8m0</code></p></td>
<td><p><code>.m16n8k64</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
<tr>
<td><p><code>mma</code></p></td>
<td><p>Sparse
with
ordered
metadata</p></td>
<td><p>Alternate floating-point format - <code>.e2m1</code>
X
(Scale)
<code>.ue8m0</code>/<code>.ue4m3</code></p></td>
<td><p><code>.m16n8k128</code></p></td>
<td><p>PTX ISA version 8.7</p></td>
</tr>
</tbody>
</table></div>




---

← [Warp Level Matrix Multiply-Accumulate Instructions](/ptx/instruction-set/warp-level-matrix/) &nbsp; | &nbsp; [Matrix Data-types](/ptx/instruction-set/warp-level-matrix/matrix-data-types) →
