---
title: "Data Movement and Conversion Instructions: prmt"
outline: [2, 4]
---

# 9.7.9.7. Data Movement and Conversion Instructions: prmt {#data-movement-and-conversion-instructions-prmt}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prmt" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`prmt`

Permute bytes from register pair.

Syntax

``` ptx
prmt.b32{.mode}  d, a, b, c;

.mode = { .f4e, .b4e, .rc8, .ecl, .ecr, .rc16 };
```

Description

Pick four arbitrary bytes from two 32-bit registers, and reassemble them into a 32-bit destination
register.

In the generic form (no mode specified), the permute control consists of four 4-bit selection
values. The bytes in the two source registers are numbered from 0 to 7: <code v-pre>{b, a} = {{b7, b6, b5, b4}, {b3, b2, b1, b0}}</code>. For each byte in the target register, a 4-bit selection value is defined.

The 3 lsbs of the selection value specify which of the 8 source bytes should be moved into the
target position. The msb defines if the byte value should be copied, or if the sign (msb of the
byte) should be replicated over all 8 bits of the target position (sign extend of the byte value);
`msb=0` means copy the literal value; `msb=1` means replicate the sign. Note that the sign
extension is only performed as part of generic form.

Thus, the four 4-bit values fully specify an arbitrary byte permute, as a `16b` permute code.



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>default mode</p></th>
<th>
<p><code>d.b3</code></p>
<p>source select</p>
</th>
<th>
<p><code>d.b2</code></p>
<p>source select</p>
</th>
<th>
<p><code>d.b1</code></p>
<p>source select</p>
</th>
<th>
<p><code>d.b0</code></p>
<p>source select</p>
</th>
</tr>
</thead>
<tbody>
<tr>
<td><p>index</p></td>
<td><p><code>c[15:12]</code></p></td>
<td><p><code>c[11:8]</code></p></td>
<td><p><code>c[7:4]</code></p></td>
<td><p><code>c[3:0]</code></p></td>
</tr>
</tbody>
</table></div>



The more specialized form of the permute control uses the two lsb’s of operand `c` (which is
typically an address pointer) to control the byte extraction.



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
<th><p>mode</p></th>
<th>
<p>selector</p>
<p><code>c[1:0]</code></p>
</th>
<th>
<p><code>d.b3</code></p>
<p>source</p>
</th>
<th>
<p><code>d.b2</code></p>
<p>source</p>
</th>
<th>
<p><code>d.b1</code></p>
<p>source</p>
</th>
<th>
<p><code>d.b0</code></p>
<p>source</p>
</th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>f4e</code> (forward 4 extract)</p></td>
<td><p>0</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>1</p></td>
<td><p>4</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td></td>
<td><p>2</p></td>
<td><p>5</p></td>
<td><p>4</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
</tr>
<tr>
<td></td>
<td><p>3</p></td>
<td><p>6</p></td>
<td><p>5</p></td>
<td><p>4</p></td>
<td><p>3</p></td>
</tr>
<tr>
<td><p><code>b4e</code> (backward 4 extract)</p></td>
<td><p>0</p></td>
<td><p>5</p></td>
<td><p>6</p></td>
<td><p>7</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>1</p></td>
<td><p>6</p></td>
<td><p>7</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td></td>
<td><p>2</p></td>
<td><p>7</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>2</p></td>
</tr>
<tr>
<td></td>
<td><p>3</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>2</p></td>
<td><p>3</p></td>
</tr>
<tr>
<td><p><code>rc8</code> (replicate 8)</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td></td>
<td><p>2</p></td>
<td><p>2</p></td>
<td><p>2</p></td>
<td><p>2</p></td>
<td><p>2</p></td>
</tr>
<tr>
<td></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>3</p></td>
</tr>
<tr>
<td><p><code>ecl</code> (edge clamp left)</p></td>
<td><p>0</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>1</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td></td>
<td><p>2</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>2</p></td>
<td><p>2</p></td>
</tr>
<tr>
<td></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>3</p></td>
</tr>
<tr>
<td><p><code>ecr</code> (edge clamp right)</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>2</p></td>
<td><p>2</p></td>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td><p><code>rc16</code> (replicate 16)</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>1</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
</tr>
<tr>
<td></td>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td></td>
<td><p>3</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
</tr>
</tbody>
</table></div>



Semantics

``` ptx
tmp64 = (b<<32) | a;  // create 8 byte source

if ( ! mode ) {
   ctl[0] = (c >>  0) & 0xf;
   ctl[1] = (c >>  4) & 0xf;
   ctl[2] = (c >>  8) & 0xf;
   ctl[3] = (c >> 12) & 0xf;
} else {
   ctl[0] = ctl[1] = ctl[2] = ctl[3] = (c >>  0) & 0x3;
}

tmp[07:00] = ReadByte( mode, ctl[0], tmp64 );
tmp[15:08] = ReadByte( mode, ctl[1], tmp64 );
tmp[23:16] = ReadByte( mode, ctl[2], tmp64 );
tmp[31:24] = ReadByte( mode, ctl[3], tmp64 );
```

PTX ISA Notes

Introduced in PTX ISA version 2.0.

Target ISA Notes

`prmt` requires `sm_20` or higher.

Examples

``` ptx
prmt.b32      r1, r2, r3, r4;
prmt.b32.f4e  r1, r2, r3, r4;
```


---

← [Data Movement and Conversion Instructions: shfl.sync](/ptx/instruction-set/data-movement-and-conversion/shfl-sync) &nbsp; | &nbsp; [Data Movement and Conversion Instructions: ld](/ptx/instruction-set/data-movement-and-conversion/ld) →
