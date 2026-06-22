---
title: "Logic and Shift Instructions: lop3"
outline: [2, 4]
---

# 9.7.8.6. Logic and Shift Instructions: lop3 {#logic-and-shift-instructions-lop3}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions-lop3" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`lop3`

Arbitrary logical operation on 3 inputs.

Syntax

``` ptx
lop3.b32 d, a, b, c, immLut;
lop3.BoolOp.b32 d|p, a, b, c, immLut, q;

.BoolOp   = { .or , .and };
```

Description

Compute bitwise logical operation on inputs `a`, `b`, `c` and store the result in destination
`d`.

Optionally, `.BoolOp` can be specified to compute the predicate result `p` by performing a
Boolean operation on the destination operand `d` with the predicate `q` in the following manner:

``` ptx
p = (d != 0) BoolOp q;
```

The sink symbol ‘\_’ may be used in place of the destination operand `d` when `.BoolOp` qualifier
is specified.

The logical operation is defined by a look-up table which, for 3 inputs, can be represented as an
8-bit value specified by operand `immLut` as described below. `immLut` is an integer constant
that can take values from 0 to 255, thereby allowing up to 256 distinct logical operations on inputs
`a`, `b`, `c`.

For a logical operation `F(a, b, c)` the value of `immLut` can be computed by applying the same
operation to three predefined constant values as follows:

``` ptx
ta = 0xF0;
tb = 0xCC;
tc = 0xAA;

immLut = F(ta, tb, tc);
```

Examples:

``` ptx
If F = (a & b & c);
immLut = 0xF0 & 0xCC & 0xAA = 0x80

If F = (a | b | c);
immLut = 0xF0 | 0xCC | 0xAA = 0xFE

If F = (a & b & ~c);
immLut = 0xF0 & 0xCC & (~0xAA) = 0x40

If F = ((a & b | c) ^ a);
immLut = (0xF0 & 0xCC | 0xAA) ^ 0xF0 = 0x1A
```

The following table illustrates computation of `immLut` for various logical operations:



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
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
<th><p>ta</p></th>
<th><p>tb</p></th>
<th><p>tc</p></th>
<th><p>Oper 0 (False)</p></th>
<th><p>Oper 1 (ta &amp; tb &amp; tc)</p></th>
<th><p>Oper 2 (ta &amp; tb &amp; ~tc)</p></th>
<th><p>…</p></th>
<th><p>Oper 254 (ta | tb | tc)</p></th>
<th><p>Oper 255 (True)</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td rowspan="8"><p>…</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>0</p></td>
<td><p>1</p></td>
<td><p>1</p></td>
</tr>
<tr>
<td colspan="3"><p><strong>immLut</strong></p></td>
<td><p><strong>0x0</strong></p></td>
<td><p><strong>0x80</strong></p></td>
<td><p><strong>0x40</strong></p></td>
<td><p><strong>…</strong></p></td>
<td><p><strong>0xFE</strong></p></td>
<td><p><strong>0xFF</strong></p></td>
</tr>
</tbody>
</table></div>



Semantics

``` ptx
F = GetFunctionFromTable(immLut); // returns the function corresponding to immLut value
d = F(a, b, c);
if (BoolOp specified) {
    p = (d != 0) BoolOp q;
}
```

PTX ISA Notes

Introduced in PTX ISA version 4.3.

Support for `.BoolOp` qualifier introduced in PTX ISA version 8.2.

Target ISA Notes

Requires `sm_50` or higher.

Qualifier `.BoolOp` requires `sm_70` or higher.

Examples

``` ptx
lop3.b32       d, a, b, c, 0x40;
lop3.or.b32  d|p, a, b, c, 0x3f, q;
lop3.and.b32 _|p, a, b, c, 0x3f, q;
```


---

← [Logic and Shift Instructions: cnot](/ptx/instruction-set/logic-and-shift/cnot) &nbsp; | &nbsp; [Logic and Shift Instructions: shf](/ptx/instruction-set/logic-and-shift/shf) →
