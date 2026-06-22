---
title: "Data Movement and Conversion Instructions: tensormap.replace"
outline: [2, 4]
---

# 9.7.9.26. Data Movement and Conversion Instructions: tensormap.replace {#data-movement-and-conversion-instructions-tensormap-replace}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-tensormap-replace" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`tensormap.replace`

Modifies the field of a tensor-map object.

Syntax

``` ptx
tensormap.replace.mode.field1{.ss}.b1024.type  [addr], new_val;
tensormap.replace.mode.field2{.ss}.b1024.type  [addr], ord, new_val;
tensormap.replace.mode.field3{.ss}.b1024.type  [addr], new_val;

.mode    = { .tile }
.field1  = { .global_address, .rank }
.field2  = { .box_dim, .global_dim, .global_stride, .element_stride  }
.field3  = { .elemtype,  .interleave_layout, .swizzle_mode, .swizzle_atomicity, .fill_mode }
.ss      = { .global, .shared::cta }
.type    = { .b32, .b64 }
```

Description

The `tensormap.replace` instruction replaces the field, specified by `.field` qualifier,
of the tensor-map object at the location specified by the address operand `addr` with a
new value. The new value is specified by the argument `new_val`.

Qualifier `.mode` specifies the mode of the [tensor-map](/ptx/state-spaces-types-and-variables#tensor-tensormap) object
located at the address operand `addr`.

Instruction type `.b1024` indicates the size of the [tensor-map](/ptx/state-spaces-types-and-variables#tensor-tensormap)
object, which is 1024 bits.

Operand `new_val` has the type `.type`. When `.field` is specified as `.global_address`
or `.global_stride`, `.type` must be `.b64`. Otherwise, `.type` must be `.b32`.

The immediate integer operand `ord` specifies the ordinal of the field across the rank of the
tensor which needs to be replaced in the [tensor-map](/ptx/state-spaces-types-and-variables#tensor-tensormap) object.

For field `.rank`, the operand `new_val` must be ones less than the desired tensor rank as
this field uses zero-based numbering.

When `.field3` is specified, the operand `new_val` must be an immediate and the
[Table 33](/ptx/instruction-set/#tensormap-new-val-validity) shows the mapping of the operand `new_val` across various fields.



<div v-pre class="ptx-html-table"><table id="tensormap-new-val-validity">
<caption>
<span>Table 33 </span><span>Tensormap new_val validity</span>
</caption>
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
<th rowspan="2"><p><strong>new_val</strong></p></th>
<th colspan="5"><p><strong>.field3</strong></p></th>
</tr>
<tr>
<th><p><strong>.elemtype</strong></p></th>
<th><p><strong>.interleave_layout</strong></p></th>
<th><p><strong>.swizzle_mode</strong></p></th>
<th><p><strong>.swizzle_atomicity</strong></p></th>
<th><p><strong>.fill_mode</strong></p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0</p></td>
<td><p><code>.u8</code></p></td>
<td><p>No interleave</p></td>
<td><p>No swizzling</p></td>
<td><p>16B</p></td>
<td><p>Zero fill</p></td>
</tr>
<tr>
<td><p>1</p></td>
<td><p><code>.u16</code></p></td>
<td><p>16B interleave</p></td>
<td><p>32B swizzling</p></td>
<td><p>32B</p></td>
<td><p>OOB-NaN fill</p></td>
</tr>
<tr>
<td><p>2</p></td>
<td><p><code>.u32</code></p></td>
<td><p>32B interleave</p></td>
<td><p>64B swizzling</p></td>
<td><p>32B + 8B flip</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>3</p></td>
<td><p><code>.s32</code></p></td>
<td><p>x</p></td>
<td><p>128B swizzling</p></td>
<td><p>64B</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>4</p></td>
<td><p><code>.u64</code></p></td>
<td><p>x</p></td>
<td><p>96B swizzling</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>5</p></td>
<td><p><code>.s64</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>6</p></td>
<td><p><code>.f16</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>7</p></td>
<td><p><code>.f32</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>8</p></td>
<td><p><code>.f32.ftz</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>9</p></td>
<td><p><code>.f64</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>10</p></td>
<td><p><code>.bf16</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>11</p></td>
<td><p><code>.tf32</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>12</p></td>
<td><p><code>.tf32.ftz</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>13</p></td>
<td><p><code>.b4x16</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>14</p></td>
<td><p><code>.b4x16_p64</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
<tr>
<td><p>15</p></td>
<td><p><code>.b6x16_p32</code>
or
<code>.b6p2x16</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
</tr>
</tbody>
</table></div>



Note

The values of `.elemtype` do not correspond to the values of the `CUtensorMapDataType` enum used in the driver API.

If no state space is specified then [Generic Addressing](/ptx/instruction-operands#generic-addressing) is used.
If the address specified by `addr` does not fall within the address window of `.global`
or `.shared::cta` state space then the behavior is undefined.

`tensormap.replace` is treated as a weak memory operation, on the entire 1024-bit opaque
[tensor-map](/ptx/state-spaces-types-and-variables#tensor-tensormap) object, in the [Memory Consistency Model](/ptx/memory-consistency-model#memory-consistency-model).

PTX ISA Notes

Introduced in PTX ISA version 8.3.

Qualifier `.swizzle_atomicity` introduced in PTX ISA version 8.6.

Qualifier `.elemtype` with values from `13` to `15`, both inclusive, is
supported in PTX ISA version 8.7 onwards.

Qualifier `.swizzle_mode` with value `4` is supported from PTX ISA version 8.8 onwards.

Target ISA Notes

Supported on following architectures:

- `sm_90a`

- `sm_100a`

- `sm_101a` (Renamed to `sm_110a` from PTX ISA version 9.0)

- `sm_120a`

- And is supported on following family-specific architectures from PTX ISA version 8.8:

  - `sm_100f` or higher in the same family

  - `sm_101f` or higher in the same family (Renamed to `sm_110f` from PTX ISA version 9.0)

  - `sm_120f` or higher in the same family

- `sm_110f` or higher in the same family

Qualifier `.swizzle_atomicity` is supported on following architectures:

- `sm_100a`

- `sm_101a` (Renamed to `sm_110a` from PTX ISA version 9.0)

- `sm_120a` (refer to [section](/ptx/instruction-set/data-movement-and-conversion/asynchronous-copy#data-movement-and-conversion-instructions-tensor-copy-restrictions)
  for restrictions on sm_120a)

- And is supported on following family-specific architectures from PTX ISA version 8.8:

  - `sm_100f` or higher in the same family

  - `sm_101f` or higher in the same family (Renamed to `sm_110f` from PTX ISA version 9.0)

  - `sm_120f` or higher in the same family

- `sm_110f` or higher in the same family

`.field3` variant `.elemtype` corresponding to `new_val` values `13`, `14`
and `15` is supported on following architectures:

- `sm_100a`

- `sm_101a` (Renamed to `sm_110a` from PTX ISA version 9.0)

- `sm_120a` (refer to [section](/ptx/instruction-set/data-movement-and-conversion/asynchronous-copy#data-movement-and-conversion-instructions-tensor-copy-restrictions)
  for restrictions on sm_120a)

- And is supported on following family-specific architectures from PTX ISA version 8.8:

  - `sm_100f` or higher in the same family

  - `sm_101f` or higher in the same family (Renamed to `sm_110f` from PTX ISA version 9.0)

  - `sm_120f` or higher in the same family

- `sm_110f` or higher in the same family

`.field3` variant `.swizzle_mode` corresponding to `new_val` value `4` is supported on
following architectures:

- `sm_103a` (refer to [section](/ptx/instruction-set/data-movement-and-conversion/asynchronous-copy#data-movement-and-conversion-instructions-tensor-copy-restrictions)
  for restrictions on sm_103a)

Examples

``` ptx
tensormap.replace.tile.global_address.shared::cta.b1024.b64   [sMem], new_val;
```


---

← [Data Movement and Conversion Instructions: Asynchronous copy](/ptx/instruction-set/data-movement-and-conversion/asynchronous-copy) &nbsp; | &nbsp; [Texture Instructions](/ptx/instruction-set/texture/) →
