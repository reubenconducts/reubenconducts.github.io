---
title: "Texturing Modes"
outline: [2, 4]
---

# 9.7.10.1. Texturing Modes {#texturing-modes}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#texturing-modes" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

For working with textures and samplers, PTX has two modes of operation. In the *unified mode,*
texture and sampler information is accessed through a single `.texref` handle. In the *independent
mode*, texture and sampler information each have their own handle, allowing them to be defined
separately and combined at the site of usage in the program.

The advantage of unified mode is that it allows 256 samplers per kernel (128 for architectures prior
to `sm_3x`), with the restriction that they correspond 1-to-1 with the 256 possible textures per
kernel (128 for architectures prior to `sm_3x`). The advantage of independent mode is that
textures and samplers can be mixed and matched, but the number of samplers is greatly restricted to
32 per kernel (16 for architectures prior to `sm_3x`).

[Table 34](/ptx/instruction-set/#texturing-modes-textures-samplers-surfaces) summarizes the number of textures, samplers and
surfaces available in different texturing modes.



<div v-pre class="ptx-html-table"><table id="texturing-modes-textures-samplers-surfaces">
<caption>
<span>Table 34 </span><span>Texture, sampler and surface limits</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Texturing mode</p></th>
<th><p>Resource</p></th>
<th><p><code>sm_1x</code>, <code>sm_2x</code></p></th>
<th><p><code>sm_3x+</code></p></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3"><p>Unified mode</p></td>
<td><p>Textures</p></td>
<td><p>128</p></td>
<td><p>256</p></td>
</tr>
<tr>
<td><p>Samplers</p></td>
<td><p>128</p></td>
<td><p>256</p></td>
</tr>
<tr>
<td><p>Surfaces</p></td>
<td><p>8</p></td>
<td><p>16</p></td>
</tr>
<tr>
<td rowspan="3"><p>Independent mode</p></td>
<td><p>Textures</p></td>
<td><p>128</p></td>
<td><p>256</p></td>
</tr>
<tr>
<td><p>Samplers</p></td>
<td><p>16</p></td>
<td><p>32</p></td>
</tr>
<tr>
<td><p>Surfaces</p></td>
<td><p>8</p></td>
<td><p>16</p></td>
</tr>
</tbody>
</table></div>



The texturing mode is selected using `.target` options `texmode_unified` and
`texmode_independent`. A PTX module may declare only one texturing mode. If no texturing mode is
declared, the module is assumed to use unified mode.

**Example**: calculate an element’s power contribution as element’s power/total number of elements.

``` ptx
.target texmode_independent
.global .samplerref tsamp1 = { addr_mode_0 = clamp_to_border,
                               filter_mode = nearest
                             };
...
.entry compute_power
  ( .param .texref tex1 )
{
  txq.width.b32  r6, [tex1]; // get tex1's width
  txq.height.b32 r5, [tex1]; // get tex1's height
  tex.2d.v4.f32.f32  {r1,r2,r3,r4}, [tex1, tsamp1, {f1,f2}];
  mul.u32 r5, r5, r6;
  add.f32 r1, r1, r2;
  add.f32 r3, r3, r4;
  add.f32 r1, r1, r3;
  cvt.f32.u32 r5, r5;
  div.f32 r1, r1, r5;
}
```


---

← [Texture Instructions](/ptx/instruction-set/texture/) &nbsp; | &nbsp; [Mipmaps](/ptx/instruction-set/texture/mipmaps) →
