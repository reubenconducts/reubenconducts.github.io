---
title: "Matrix Data-types"
outline: [2, 4]
---

# 9.7.14.2. Matrix Data-types {#warp-level-matrix-data-types}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-data-types" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The matrix multiply and accumulate operation is supported separately on integer, floating-point,
sub-byte integer and single bit data-types. All operands must contain the same basic type kind,
i.e., integer or floating-point.

For floating-point matrix multiply and accumulate operation, different matrix operands may have
different precision, as described later.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Data-type</p></th>
<th><p>Multiplicands (A or B)</p></th>
<th><p>Accumulators (C or D)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>Integer</p></td>
<td><p><code>.u8</code>, <code>.s8</code></p></td>
<td><p><code>.s32</code></p></td>
</tr>
<tr>
<td><p>Floating Point</p></td>
<td><p><code>.f16</code></p></td>
<td><p><code>.f16</code>, <code>.f32</code></p></td>
</tr>
<tr>
<td><p>Alternate floating Point</p></td>
<td><p><code>.bf16</code></p></td>
<td><p><code>.f32</code></p></td>
</tr>
<tr>
<td><p>Alternate floating Point</p></td>
<td><p><code>.tf32</code></p></td>
<td><p><code>.f32</code></p></td>
</tr>
<tr>
<td><p>Alternate floating Point</p></td>
<td><p><code>.e4m3</code> or <code>.e5m2</code> or
<code>.e3m2</code> or <code>.e2m3</code> or
<code>.e2m1</code></p></td>
<td><p><code>.f16</code>, <code>.f32</code></p></td>
</tr>
<tr>
<td><p>Alternate floating Point
with scale</p></td>
<td><p><code>.e4m3</code> or <code>.e5m2</code> or
<code>.e3m2</code> or <code>.e2m3</code> or
<code>.e2m1</code> X (Scale)
<code>.ue8m0</code></p></td>
<td><p><code>.f32</code></p></td>
</tr>
<tr>
<td><p>Alternate floating Point
with scale</p></td>
<td><p><code>.e2m1</code> X (Scale)
<code>.ue8m0</code> or <code>.ue4m3</code></p></td>
<td><p><code>.f32</code></p></td>
</tr>
<tr>
<td><p>Floating Point</p></td>
<td><p><code>.f64</code></p></td>
<td><p><code>.f64</code></p></td>
</tr>
<tr>
<td><p>Sub-byte integer</p></td>
<td><p>both <code>.u4</code> or both <code>.s4</code></p></td>
<td><p><code>.s32</code></p></td>
</tr>
<tr>
<td><p>Single-bit integer</p></td>
<td><p><code>.b1</code></p></td>
<td><p><code>.s32</code></p></td>
</tr>
</tbody>
</table></div>




---

← [Matrix Shape](/ptx/instruction-set/warp-level-matrix/matrix-shape) &nbsp; | &nbsp; [Block Scaling for mma.sync](/ptx/instruction-set/warp-level-matrix/mma-sync) →
