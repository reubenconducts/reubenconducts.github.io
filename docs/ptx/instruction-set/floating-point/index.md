---
title: "Floating-Point Instructions"
outline: [2, 4]
---

# 9.7.3. Floating-Point Instructions {#floating-point-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

Floating-point instructions operate on `.f32` and `.f64` register operands and constant
immediate values. The floating-point instructions are:

- `testp`

- `copysign`

- `add`

- `sub`

- `mul`

- `fma`

- `mad`

- `div`

- `abs`

- `neg`

- `min`

- `max`

- `rcp`

- `sqrt`

- `rsqrt`

- `sin`

- `cos`

- `lg2`

- `ex2`

- `tanh`

Instructions that support rounding modifiers are IEEE-754 compliant. Double-precision instructions
support subnormal inputs and results. Single-precision instructions support subnormal inputs and
results by default for `sm_20` and subsequent targets, and flush subnormal inputs and results to
sign-preserving zero for `sm_1x` targets. The optional `.ftz` modifier on single-precision
instructions provides backward compatibility with `sm_1x` targets by flushing subnormal inputs and
results to sign-preserving zero regardless of the target architecture.

Single-precision `add`, `sub`, `mul`, and `mad` support saturation of results to the range
\[0.0, 1.0\], with `NaN`s being flushed to positive zero. `NaN` payloads are supported for
double-precision instructions (except for `rcp.approx.ftz.f64` and `rsqrt.approx.ftz.f64`, which
maps input `NaN`s to a canonical `NaN`). Single-precision instructions return an unspecified
`NaN`. Note that future implementations may support `NaN` payloads for single-precision
instructions, so PTX programs should not rely on the specific single-precision `NaN`s being
generated.

[Table 29](/ptx/instruction-set/#floating-point-instructions-summary-of-floating-point-instructions) summarizes
floating-point instructions in PTX.



<div v-pre class="ptx-html-table"><table id="floating-point-instructions-summary-of-floating-point-instructions">
<caption>
<span>Table 29 </span><span>Summary of Floating-Point Instructions</span>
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
</colgroup>
<thead>
<tr>
<th><p>Instruction</p></th>
<th><p>.rn</p></th>
<th><p>.rz</p></th>
<th><p>.rm</p></th>
<th><p>.rp</p></th>
<th><p>.ftz</p></th>
<th><p>.sat</p></th>
<th><p>Notes</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>{add,sub,mul}.rnd.f32</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>If no rounding modifier is specified,
default is <code>.rn</code> and instructions may
be folded into a multiply-add.</p></td>
</tr>
<tr>
<td><p><code>{add,sub,mul}.rnd.f64</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>If no rounding modifier is specified,
default is <code>.rn</code> and instructions may
be folded into a multiply-add.</p></td>
</tr>
<tr>
<td><p><code>mad.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td>
<p><code>.target sm_1x</code></p>
<p>No rounding modifier.</p>
</td>
</tr>
<tr>
<td><p><code>{mad,fma}.rnd.f32</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td>
<p><code>.target sm_20</code> or higher</p>
<p><code>mad.f32</code> and <code>fma.f32</code> are the same.</p>
</td>
</tr>
<tr>
<td><p><code>{mad,fma}.rnd.f64</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p><code>mad.f64</code> and <code>fma.f64</code> are the same.</p></td>
</tr>
<tr>
<td><p><code>div.full.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p>No rounding modifier.</p></td>
</tr>
<tr>
<td><p><code>{div,rcp,sqrt}.approx.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
</tr>
<tr>
<td><p><code>rcp.approx.ftz.f64</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p><code>.target sm_20</code> or higher</p></td>
</tr>
<tr>
<td><p><code>{div,rcp,sqrt}.rnd.f32</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p><code>.target sm_20</code> or higher</p></td>
</tr>
<tr>
<td><p><code>{div,rcp,sqrt}.rnd.f64</code></p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p><code>.target sm_20</code> or higher</p></td>
</tr>
<tr>
<td><p><code>{abs,neg,min,max}.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td></td>
</tr>
<tr>
<td><p><code>{abs,neg,min,max}.f64</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td></td>
</tr>
<tr>
<td><p><code>rsqrt.approx.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td></td>
</tr>
<tr>
<td><p><code>rsqrt.approx.f64</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td></td>
</tr>
<tr>
<td><p><code>rsqrt.approx.ftz.f64</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td><p><code>.target sm_20</code> or higher</p></td>
</tr>
<tr>
<td><p><code>{sin,cos,lg2,ex2}.approx.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>x</p></td>
<td><p>n/a</p></td>
<td></td>
</tr>
<tr>
<td><p><code>tanh.approx.f32</code></p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p>n/a</p></td>
<td><p><code>.target sm_75</code> or higher</p></td>
</tr>
</tbody>
</table></div>



**Instructions in this family (each linked to its own page):**

- [9.7.3.1 Floating Point Instructions: testp](/ptx/instruction-set/floating-point/testp)
- [9.7.3.2 Floating Point Instructions: copysign](/ptx/instruction-set/floating-point/copysign)
- [9.7.3.3 Floating Point Instructions: add](/ptx/instruction-set/floating-point/add)
- [9.7.3.4 Floating Point Instructions: sub](/ptx/instruction-set/floating-point/sub)
- [9.7.3.5 Floating Point Instructions: mul](/ptx/instruction-set/floating-point/mul)
- [9.7.3.6 Floating Point Instructions: fma](/ptx/instruction-set/floating-point/fma)
- [9.7.3.7 Floating Point Instructions: mad](/ptx/instruction-set/floating-point/mad)
- [9.7.3.8 Floating Point Instructions: div](/ptx/instruction-set/floating-point/div)
- [9.7.3.9 Floating Point Instructions: abs](/ptx/instruction-set/floating-point/abs)
- [9.7.3.10 Floating Point Instructions: neg](/ptx/instruction-set/floating-point/neg)
- [9.7.3.11 Floating Point Instructions: min](/ptx/instruction-set/floating-point/min)
- [9.7.3.12 Floating Point Instructions: max](/ptx/instruction-set/floating-point/max)
- [9.7.3.13 Floating Point Instructions: rcp](/ptx/instruction-set/floating-point/rcp)
- [9.7.3.14 Floating Point Instructions: rcp.approx.ftz.f64](/ptx/instruction-set/floating-point/rcp-approx-ftz-f64)
- [9.7.3.15 Floating Point Instructions: sqrt](/ptx/instruction-set/floating-point/sqrt)
- [9.7.3.16 Floating Point Instructions: rsqrt](/ptx/instruction-set/floating-point/rsqrt)
- [9.7.3.17 Floating Point Instructions: rsqrt.approx.ftz.f64](/ptx/instruction-set/floating-point/rsqrt-approx-ftz-f64)
- [9.7.3.18 Floating Point Instructions: sin](/ptx/instruction-set/floating-point/sin)
- [9.7.3.19 Floating Point Instructions: cos](/ptx/instruction-set/floating-point/cos)
- [9.7.3.20 Floating Point Instructions: lg2](/ptx/instruction-set/floating-point/lg2)
- [9.7.3.21 Floating Point Instructions: ex2](/ptx/instruction-set/floating-point/ex2)
- [9.7.3.22 Floating Point Instructions: tanh](/ptx/instruction-set/floating-point/tanh)


---

← [Extended-Precision Arithmetic Instructions: madc](/ptx/instruction-set/extended-precision-integer-arithmetic/madc) &nbsp; | &nbsp; [Floating Point Instructions: testp](/ptx/instruction-set/floating-point/testp) →
