---
title: "Texture Instructions: txq"
outline: [2, 4]
---

# 9.7.10.5. Texture Instructions: txq {#texture-instructions-txq}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#texture-instructions-txq" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`txq`

Query texture and sampler attributes.

Syntax

``` ptx
txq.tquery.b32         d, [a];       // texture attributes
txq.level.tlquery.b32  d, [a], lod;  // texture attributes
txq.squery.b32         d, [a];       // sampler attributes

.tquery  = { .width, .height, .depth,
             .channel_data_type, .channel_order,
             .normalized_coords, .array_size,
             .num_mipmap_levels, .num_samples};

.tlquery = { .width, .height, .depth };

.squery  = { .force_unnormalized_coords, .filter_mode,
             .addr_mode_0, addr_mode_1, addr_mode_2 };
```

Description

Query an attribute of a texture or sampler. Operand `a` is either a `.texref` or `.samplerref` variable, or a `.u64` register.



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
<td><p>Unsigned integer corresponding to source language’s channel data type
enumeration. If the source language combines channel data type and channel
order into a single enumeration type, that value is returned for both
<code>channel_data_type</code> and channel_order queries.</p></td>
</tr>
<tr>
<td><p><code>.channel_order</code></p></td>
<td><p>Unsigned integer corresponding to source language’s channel order
enumeration. If the source language combines channel data type and channel
order into a single enumeration type, that value is returned for both
<code>channel_data_type</code> and <code>channel_order</code> queries.</p></td>
</tr>
<tr>
<td><p><code>.normalized_coords</code></p></td>
<td><p><code>1</code> (<code>True</code>) or <code>0</code> (<code>False</code>).</p></td>
</tr>
<tr>
<td><p><code>.force_unnormalized_coords</code></p></td>
<td><p><code>1</code> (<code>True)</code> or <code>0</code> (<code>False).</code> Defined only for <code>.samplerref</code>
variables in independent texture mode. Overrides the <code>normalized_coords</code>
field of a <code>.texref</code> variable used with a <code>.samplerref</code> in a <code>tex</code>
instruction.</p></td>
</tr>
<tr>
<td><p><code>.filter_mode</code></p></td>
<td><p>Integer from <code>enum { nearest, linear }</code></p></td>
</tr>
<tr>
<td>
<p><code>.addr_mode_0</code></p>
<p><code>.addr_mode_1</code></p>
<p><code>.addr_mode_2</code></p>
</td>
<td><p>Integer from
<code>enum { wrap, mirror, clamp_ogl, clamp_to_edge, clamp_to_border }</code></p></td>
</tr>
<tr>
<td><p><code>.array_size</code></p></td>
<td><p>For a texture array, number of textures in array, 0 otherwise.</p></td>
</tr>
<tr>
<td><p><code>.num_mipmap_levels</code></p></td>
<td><p>For a mipmapped texture, number of levels of details (LOD), 0 otherwise.</p></td>
</tr>
<tr>
<td><p><code>.num_samples</code></p></td>
<td><p>For a multi-sample texture, number of samples, 0 otherwise.</p></td>
</tr>
</tbody>
</table></div>



Texture attributes are queried by supplying a `.texref` argument to `txq`. In unified mode,
sampler attributes are also accessed via a `.texref` argument, and in independent mode sampler
attributes are accessed via a separate `.samplerref` argument.

`txq.level`

`txq.level` requires an additional 32bit integer argument, `lod`, which specifies LOD and
queries requested attribute for the specified LOD.

Indirect texture access

Beginning with PTX ISA version 3.1, indirect texture access is supported in unified mode for target
architecture `sm_20` or higher. In indirect access, operand `a` is a `.u64` register holding
the address of a `.texref` variable.

PTX ISA Notes

Introduced in PTX ISA version 1.5.

Channel data type and channel order queries were added in PTX ISA version 2.1.

The `.force_unnormalized_coords` query was added in PTX ISA version 2.2.

Indirect texture access introduced in PTX ISA version 3.1.

`.array_size`, `.num_mipmap_levels`, `.num_samples` samples queries were added in PTX ISA
version 4.1.

`txq.level` introduced in PTX ISA version 4.3.

Target ISA Notes

Supported on all target architectures.

Indirect texture access requires `sm_20` or higher.

Querying the number of mipmap levels requires `sm_20` or higher.

Querying the number of samples requires `sm_30` or higher.

`txq.level` requires `sm_30` or higher.

Examples

``` ptx
txq.width.b32       %r1, [tex_A];
txq.filter_mode.b32 %r1, [tex_A];   // unified mode
txq.addr_mode_0.b32 %r1, [smpl_B];  // independent mode
txq.level.width.b32 %r1, [tex_A], %r_lod;
```


---

← [Texture Instructions: tld4](/ptx/instruction-set/texture/tld4) &nbsp; | &nbsp; [Texture Instructions: istypep](/ptx/instruction-set/texture/istypep) →
