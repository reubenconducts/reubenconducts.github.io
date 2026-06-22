---
title: "Surface Instructions: suq"
outline: [2, 4]
---

# 9.7.11.4. Surface Instructions: suq {#surface-instructions-suq}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#surface-instructions-suq" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`suq`

Query a surface attribute.

Syntax

``` ptx
suq.query.b32   d, [a];

.query = { .width, .height, .depth,
           .channel_data_type, .channel_order,
           .array_size, .memory_layout };
```

Description

Query an attribute of a surface. Operand `a` is a `.surfref` variable or a `.u64` register.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Query</p></th>
<th><p>Returns</p></th>
</tr>
</thead>
<tbody>
<tr>
<td>
<p><code>.width</code></p>
<p><code>.height</code></p>
<p><code>.depth</code></p>
</td>
<td><p>value in elements</p></td>
</tr>
<tr>
<td><p><code>.channel_data_type</code></p></td>
<td><p>Unsigned integer corresponding to source language’s channel data
type enumeration. If the source language combines channel data
type and channel order into a single enumeration type, that value
is returned for both <code>channel_data_type</code> and <code>channel_order</code>
queries.</p></td>
</tr>
<tr>
<td><p><code>.channel_order</code></p></td>
<td><p>Unsigned integer corresponding to source language’s channel order
enumeration. If the source language combines channel data type and
channel order into a single enumeration type, that value is
returned for both <code>channel_data_type</code> and <code>channel_order</code>
queries.</p></td>
</tr>
<tr>
<td><p><code>.array_size</code></p></td>
<td><p>For a surface array, number of surfaces in array, 0 otherwise.</p></td>
</tr>
<tr>
<td><p><code>.memory_layout</code></p></td>
<td><p><code>1</code> for surface with linear memory layout; <code>0</code> otherwise</p></td>
</tr>
</tbody>
</table></div>



Indirect surface access

Beginning with PTX ISA version 3.1, indirect surface access is supported for target architecture
`sm_20` or higher. In indirect access, operand `a` is a `.u64` register holding the address of
a `.surfref` variable.

PTX ISA Notes

Introduced in PTX ISA version 1.5.

Channel data type and channel order queries added in PTX ISA version 2.1.

Indirect surface access introduced in PTX ISA version 3.1.

The `.array_size` query was added in PTX ISA version 4.1.

The `.memory_layout` query was added in PTX ISA version 4.2.

Target ISA Notes

Supported on all target architectures.

Indirect surface access requires `sm_20` or higher.

Examples

``` ptx
suq.width.b32       %r1, [surf_A];
```


---

← [Surface Instructions: sured](/ptx/instruction-set/surface/sured) &nbsp; | &nbsp; [Control Flow Instructions](/ptx/instruction-set/control-flow/) →
