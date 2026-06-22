---
title: "Matrix Shape"
outline: [2, 4]
---

# 9.7.15.2. Matrix Shape {#asynchronous-warpgroup-level-matrix-shape}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shape" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The matrix multiply and accumulate operations support a limited set of shapes for the operand
matrices A, B and D. The shapes of all three matrix operands are collectively described by the tuple
`MxNxK`, where A is an `MxK` matrix, B is a `KxN` matrix, while D is a `MxN` matrix.

The following matrix shapes are supported for the specified types for the `wgmma.mma_async`
operation:



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Multiplicand Data type</p></th>
<th><p>Sparsity</p></th>
<th><p>Shape</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>Floating-point - <code>.f16</code></p></td>
<td rowspan="2"><p>Dense</p></td>
<td rowspan="3"><p><code>.m64n8k16</code>, <code>.m64n16k16</code>, <code>.m64n24k16</code>, <code>.m64n32k16</code>, <code>.m64n40k16</code>,
<code>.m64n48k16</code>, <code>.m64n56k16</code>, <code>.m64n64k16</code>, <code>.m64n72k16</code>, <code>.m64n80k16</code>,
<code>.m64n88k16</code>, <code>.m64n96k16</code>, <code>.m64n104k16</code>, <code>.m64n112k16</code>, <code>.m64n120k16</code>,
<code>.m64n128k16</code>, <code>.m64n136k16</code>, <code>.m64n144k16</code>, <code>.m64n152k16</code>, <code>.m64n160k16</code>,
<code>.m64n168k16</code>, <code>.m64n176k16</code>, <code>.m64n184k16</code>, <code>.m64n192k16</code>, <code>.m64n200k16</code>,
<code>.m64n208k16</code>, <code>.m64n216k16</code>, <code>.m64n224k16</code>, <code>.m64n232k16</code>, <code>.m64n240k16</code>,
<code>.m64n248k16</code>, <code>.m64n256k16</code></p></td>
</tr>
<tr>
<td><p>Alternate floating-point
format - <code>.bf16</code></p></td>
</tr>
<tr>
<td><p>Alternate floating-point
format - <code>.tf32</code></p></td>
<td><p>Sparse</p></td>
</tr>
<tr>
<td><p>Alternate floating-point
format - <code>.tf32</code></p></td>
<td><p>Dense</p></td>
<td><p><code>.m64n8k8</code>, <code>.m64n16k8</code>, <code>.m64n24k8</code>, <code>.m64n32k8</code>, <code>.m64n40k8</code>,
<code>.m64n48k8</code>, <code>.m64n56k8</code>, <code>.m64n64k8</code>, <code>.m64n72k8</code>, <code>.m64n80k8</code>,
<code>.m64n88k8</code>, <code>.m64n96k8</code>, <code>.m64n104k8</code>, <code>.m64n112k8</code>, <code>.m64n120k8</code>,
<code>.m64n128k8</code>, <code>.m64n136k8</code>, <code>.m64n144k8</code>, <code>.m64n152k8</code>, <code>.m64n160k8</code>,
<code>.m64n168k8</code>, <code>.m64n176k8</code>, <code>.m64n184k8</code>, <code>.m64n192k8</code>, <code>.m64n200k8</code>,
<code>.m64n208k8</code>, <code>.m64n216k8</code>, <code>.m64n224k8</code>, <code>.m64n232k8</code>, <code>.m64n240k8</code>,
<code>.m64n248k8</code>, <code>.m64n256k8</code></p></td>
</tr>
<tr>
<td><p>Alternate floating-point
format - <code>.e4m3</code>/
<code>.e5m2</code></p></td>
<td><p>Dense</p></td>
<td rowspan="3"><p><code>.m64n8k32</code>, <code>.m64n16k32</code>, <code>.m64n24k32</code>, <code>.m64n32k32</code>, <code>.m64n40k32</code>,
<code>.m64n48k32</code>, <code>.m64n56k32</code>, <code>.m64n64k32</code>, <code>.m64n72k32</code>, <code>.m64n80k32</code>,
<code>.m64n88k32</code>, <code>.m64n96k32</code>, <code>.m64n104k32</code>, <code>.m64n112k32</code>, <code>.m64n120k32</code>,
<code>.m64n128k32</code>, <code>.m64n136k32</code>, <code>.m64n144k32</code>, <code>.m64n152k32</code>, <code>.m64n160k32</code>,
<code>.m64n168k32</code>, <code>.m64n176k32</code>, <code>.m64n184k32</code>, <code>.m64n192k32</code>, <code>.m64n200k32</code>,
<code>.m64n208k32</code>, <code>.m64n216k32</code>, <code>.m64n224k32</code>, <code>.m64n232k32</code>, <code>.m64n240k32</code>,
<code>.m64n248k32</code>, <code>.m64n256k32</code></p></td>
</tr>
<tr>
<td><p>Floating point - <code>.f16</code></p></td>
<td rowspan="2"><p>Sparse</p></td>
</tr>
<tr>
<td><p>Altername floating-point
format - <code>.bf16</code></p></td>
</tr>
<tr>
<td><p>Integer - <code>.u8</code>/<code>.s8</code></p></td>
<td><p>Dense</p></td>
<td><p><code>.m64n8k32</code>, <code>.m64n16k32</code>, <code>.m64n24k32</code>, <code>.m64n32k32</code>, <code>.m64n48k32</code>,
<code>.m64n64k32</code>, <code>.m64n80k32</code>, <code>.m64n96k32</code>, <code>.m64n112k32</code>, <code>.m64n128k32</code>,
<code>.m64n144k32</code>, <code>.m64n160k32</code>, <code>.m64n176k32</code>, <code>.m64n192k32</code>, <code>.m64n208k32</code>,
<code>.m64n224k32</code>, <code>.m64n240k32</code>, <code>.m64n256k32</code></p></td>
</tr>
<tr>
<td><p>Alternate floating-point
format - <code>.e4m3</code>/
<code>.e5m2</code></p></td>
<td><p>Sparse</p></td>
<td><p><code>.m64n8k64</code>, <code>.m64n16k64</code>, <code>.m64n24k64</code>, <code>.m64n32k64</code>, <code>.m64n40k64</code>,
<code>.m64n48k64</code>, <code>.m64n56k64</code>, <code>.m64n64k64</code>, <code>.m64n72k64</code>, <code>.m64n80k64</code>,
<code>.m64n88k64</code>, <code>.m64n96k64</code>, <code>.m64n104k64</code>, <code>.m64n112k64</code>, <code>.m64n120k64</code>,
<code>.m64n128k64</code>, <code>.m64n136k64</code>, <code>.m64n144k64</code>, <code>.m64n152k64</code>, <code>.m64n160k64</code>,
<code>.m64n168k64</code>, <code>.m64n176k64</code>, <code>.m64n184k64</code>, <code>.m64n192k64</code>, <code>.m64n200k64</code>,
<code>.m64n208k64</code>, <code>.m64n216k64</code>, <code>.m64n224k64</code>, <code>.m64n232k64</code>, <code>.m64n240k64</code>,
<code>.m64n248k64</code>, <code>.m64n256k64</code></p></td>
</tr>
<tr>
<td><p>Integer - <code>.u8</code>/<code>.s8</code></p></td>
<td><p>Sparse</p></td>
<td><p><code>.m64n8k64</code>, <code>.m64n16k64</code>, <code>.m64n24k64</code>, <code>.m64n32k64</code>, <code>.m64n48k64</code>,
<code>.m64n64k64</code>, <code>.m64n80k64</code>, <code>.m64n96k64</code>, <code>.m64n112k64</code>, <code>.m64n128k64</code>,
<code>.m64n144k64</code>, <code>.m64n160k64</code>, <code>.m64n176k64</code>, <code>.m64n192k64</code>, <code>.m64n208k64</code>,
<code>.m64n224k64</code>, <code>.m64n240k64</code>, <code>.m64n256k64</code></p></td>
</tr>
<tr>
<td><p>Single-bit - <code>.b1</code></p></td>
<td><p>Dense</p></td>
<td><p><code>.m64n8k256</code>, <code>.m64n16k256</code>, <code>.m64n24k256</code>, <code>.m64n32k256</code>, <code>.m64n48k256</code>,
<code>.m64n64k256</code>, <code>.m64n80k256</code>, <code>.m64n96k256</code>, <code>.m64n112k256</code>,
<code>.m64n128k256</code>, <code>.m64n144k256</code>, <code>.m64n160k256</code>, <code>.m64n176k256</code>,
<code>.m64n192k256</code>, <code>.m64n208k256</code>, <code>.m64n224k256</code>, <code>.m64n240k256</code>,
<code>.m64n256k256</code></p></td>
</tr>
</tbody>
</table></div>




---

← [Warpgroup](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/warpgroup) &nbsp; | &nbsp; [Matrix Data-types](/ptx/instruction-set/asynchronous-warpgroup-level-matrix/matrix-data-types) →
