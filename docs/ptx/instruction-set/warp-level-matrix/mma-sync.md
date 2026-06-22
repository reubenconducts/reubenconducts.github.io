---
title: "Block Scaling for mma.sync"
outline: [2, 4]
---

# 9.7.14.3. Block Scaling for mma.sync {#warp-level-block-scaling}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-block-scaling" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The `mma` instruction with the following `.kind` qualifier:

- `.kind::mxf8f6f4`

- `.kind::mxf4`

- `.kind::mxf4nvf4`

perform matrix multiplication with block scaling. This operation has the following form:
`D = (A * scale_A) * (B * scale_B) + C`.

For a `scale_A` matrix of shape *M x SFA_N*, each row of matrix `A` is divided into
*SFA_N* number of chunks and each chunk of a row is multiplied with the corresponding
element (henceforth referred as *SF_A*) from the same row of `scale_A`.

Similarly, for a `scale_B` matrix of shape *SFB_M x N*, each column of matrix `B` is
divided into the *SFB_M* number of chunks and each chunk of a column is multiplied with
the corresponding element (henceforth referred as *SF_B*) from the same column of `scale_B`.

[Figure 42](/ptx/instruction-set/#mma-block-scaling) shows an example of `mma` with block scaling of `scale_vec::2X`.

![\_images/mma-block-scaling.png](/ptx-images/mma-block-scaling.png)

Figure 42 `mma` with block scaling of `.scale_vec::2X`

The shapes for `scale_A` and `scale_B` matrices depend upon the qualifier `.scale_vec_size`
as shown in [Table 35](/ptx/instruction-set/#mma-scale-vec-matrix-shape).

| .scale_vec_size  | Shape of scale_A | Shape of scale_B |
|------------------|------------------|------------------|
| `.scale_vec::1X` | M x 1            | 1 x N            |
| `.scale_vec::2X` | M x 2            | 2 x N            |
| `.scale_vec::4X` | M x 4            | 4 x N            |

Table 35 Shapes for scale matrices depending upon `.scale_vec_size` qualifier {#mma-scale-vec-matrix-shape}

The valid combination of the exact element types and the `.scale_vec_size` are listed in
[Table 36](/ptx/instruction-set/#mma-scaling-kind-type-valid-combination).



<div v-pre class="ptx-html-table"><table id="mma-scaling-kind-type-valid-combination">
<caption>
<span>Table 36 </span><span>Valid combinations of <code>.scale_vec_size</code> and <code>.kind</code> qualifier</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>.kind::*</p></th>
<th><p>Element Data Type
.atype and .btype</p></th>
<th><p>Scale Data Type
.stype</p></th>
<th><p>.scale_vec_size</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>.kind::mxf8f6f4</code></p></td>
<td><p><code>.e4m3</code>, <code>.e5m2</code>
<code>.e3m2</code>, <code>.e2m3</code>
<code>.e2m1</code></p></td>
<td><p><code>.ue8m0</code></p></td>
<td><p><code>.scale_vec::1X</code></p></td>
</tr>
<tr>
<td><p><code>.kind::mxf4</code></p></td>
<td><p><code>.e2m1</code></p></td>
<td><p><code>.ue8m0</code></p></td>
<td><p><code>.scale_vec::2X</code></p></td>
</tr>
<tr>
<td rowspan="2"><p><code>.kind::mxf4nvf4</code></p></td>
<td><p><code>.e2m1</code></p></td>
<td><p><code>.ue8m0</code></p></td>
<td><p><code>.scale_vec::2X</code>,
<code>.scale_vec::4X</code></p></td>
</tr>
<tr>
<td><p><code>.e2m1</code></p></td>
<td><p><code>.ue4m3</code></p></td>
<td><p><code>.scale_vec::4X</code></p></td>
</tr>
</tbody>
</table></div>



The `scale-a-data` and `scale-b-data` argument provides metadata for `scale_A` and
`scale_B` matrices respectively. The tuple `{byte-id-a, thread-id-a}` and
`{byte-id-b, thread-id-b}` provides the selector information to choose elements
*SF_A* and *SF_B* from corresponding metadata arguments `scale-a-data` and
`scale-b-data`.
The tuple `{byte-id-a, thread-id-a}` allows to select the scale matrix element *SF_A*
from `scale-a-data`. Similarly, the tuple `{byte-id-b, thread-id-b}` allows to select
the scale matrix element *SF_B* from `scale-b-data`.

The components `thread-id-a`, `thread-id-b` decides which threads among the quad
contribute the *SF_A* and *SF_B* values. The following listing describes the impact
of thread selector component `thread-id-a`, `thread-id-b`:

- One thread-pair within the quad determined by `thread-id-a`, contributes the *SF_A*
  values. The value of 0 selects lower two threads whereas value of 1 selects upper two
  threads from the quad. In other words, when `thread-id-a` set to 0, thread-pair
  satisfying: `%laneid` % 4 == 0 or 1 provides the *SF_A*. In contrast when
  `thread-id-a` set to 1, thread-pair satisfying: `%laneid` % 4 == 2 or 3 provides
  the *SF_A*. Refer [Figure 43](/ptx/instruction-set/#mma-scaling-thread-id-a-selection) for more details.

  ![\_images/mma-scaling-thread-id-a-selection.png](/ptx-images/mma-scaling-thread-id-a-selection.png)
  Figure 43 Selection of set of values for *SF_A* based on `thread-id-a`

- One thread within the quad, determined by `thread-id-b`, contributes the *SF_B*
  value. In other words, each thread satisfying: `%laneid` % 4 == `thread-id-b`
  provides the *SF_B*. Refer [Figure 44](/ptx/instruction-set/#mma-scaling-thread-id-b-selection) for more details.

  ![\_images/mma-scaling-thread-id-b-selection.png](/ptx-images/mma-scaling-thread-id-b-selection.png)
  Figure 44 Selection of set of values for *SF_B* based on `thread-id-b`

The arguments `byte-id-a`, `byte-id-b` selects which bytes from the `scale-a-data`,
`scale-b-data` contribute the *SF_A* and *SF_B* values. The following listing describes
implications of `.scale_vec_size` qualifier on byte selector component `byte-id-a`,
`byte-id-b`:

- When `.scale_vec_size` is `.scale_vec::1X`

  - One byte each within `scale-a-data` and `scale-b-data` determined by `byte-id-a`,
    `byte-id-b` respectively contributes the *SF_A* and *SF_B* values.

- When `.scale_vec_size` is `.scale_vec::2X`

  - One byte-pair (two bytes) within `scale-a-data` and `scale-b-data` determined by
    `byte-id-a` and `byte-id-b` contributes the *SF_A* and *SF_B* values. The value
    of 0 selects lower two bytes whereas value of 2 selects upper two bytes from the
    corresponding metadata value.

- When `.scale_vec_size` is `.scale_vec::4X`

  - All four bytes within `scale-a-data` and `scale-b-data` contribute the values.
    Hence, `byte-id-a`, `byte-id-b` must be zero.

Refer [Figure 45](/ptx/instruction-set/#mma-scaling-byte-id-selection) for more details.

![\_images/mma-scaling-byte-id-selection.png](/ptx-images/mma-scaling-byte-id-selection.png)

Figure 45 Selection of set of values for *SF_A* or *SF_B* based on `byte-id-a` or `byte-id-b`

[Table 37](/ptx/instruction-set/#mma-scaling-valid-values-of-selector-components) enumerates the valid values for
various selector components. Any other value results in an undefined behavior.



<div v-pre class="ptx-html-table"><table id="mma-scaling-valid-values-of-selector-components">
<caption>
<span>Table 37 </span><span>Valid values for various selector components</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th rowspan="2"><p>.scale_vec_size</p></th>
<th colspan="4"><p>Selector Components</p></th>
</tr>
<tr>
<th><p>byte-id-a</p></th>
<th><p>thread-id-a</p></th>
<th><p>byte-id-b</p></th>
<th><p>thread-id-b</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>scale_vec::1X</code></p></td>
<td><p>[0, 1, 2, 3]</p></td>
<td rowspan="3"><p>[0, 1]</p></td>
<td><p>[0, 1, 2, 3]</p></td>
<td rowspan="3"><p>[0, 1, 2, 3]</p></td>
</tr>
<tr>
<td><p><code>scale_vec::2X</code></p></td>
<td><p>[0, 2]</p></td>
<td><p>[0, 2]</p></td>
</tr>
<tr>
<td><p><code>scale_vec::4X</code></p></td>
<td><p>0</p></td>
<td><p>0</p></td>
</tr>
</tbody>
</table></div>




---

← [Matrix Data-types](/ptx/instruction-set/warp-level-matrix/matrix-data-types) &nbsp; | &nbsp; [Matrix multiply-accumulate operation using wmma instructions](/ptx/instruction-set/warp-level-matrix/wmma) →
