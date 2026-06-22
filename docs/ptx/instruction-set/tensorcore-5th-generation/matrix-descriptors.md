---
title: "Matrix Descriptors"
outline: [2, 4]
---

# 9.7.16.4. Matrix Descriptors {#tcgen05-matrix-descriptors}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-descriptors" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

There are three kinds of matrix descriptors used by the `tcgen05` family of instructions.

## 9.7.16.4.1. Shared memory descriptor {#tcgen05-shared-memory-descriptor}

The shared memory descriptor describes the properties of multiplicand matrix in shared
memory including its location in the shared memory of the current *CTA*. It is a 64-bit
value contained in a register with the following layout:



<div v-pre class="ptx-html-table"><table id="tcgen05-shared-memory-desc-layout">
<caption>
<span>Table 40 </span><span>Shared memory descriptor layout</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Bit-field</p></th>
<th><p>Size in bits</p></th>
<th><p>Description</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0-13</p></td>
<td><p>14</p></td>
<td><p>matrix-descriptor-encode (Matrix start address)</p></td>
</tr>
<tr>
<td><p>14-15</p></td>
<td><p>2</p></td>
<td><p>Reserved</p></td>
</tr>
<tr>
<td><p>16-29</p></td>
<td><p>14</p></td>
<td>
<p>matrix-descriptor-encode
(<a href="/ptx/instruction-set/tensorcore-5th-generation/major-ness-supported-by-strides#tcgen05-leading-dimension-byte-offset"><span>Leading dimension byte offset relative</span></a>)</p>
<p>OR</p>
<p>matrix-descriptor-encode
(<a href="/ptx/instruction-set/tensorcore-5th-generation/major-ness-supported-by-strides#tcgen05-leading-dimension-byte-offset"><span>Leading dimension byte address absolute</span></a>)</p>
</td>
</tr>
<tr>
<td><p>30-31</p></td>
<td><p>2</p></td>
<td><p>Reserved</p></td>
</tr>
<tr>
<td><p>32-45</p></td>
<td><p>14</p></td>
<td><p>matrix-descriptor-encode
(<a href="/ptx/instruction-set/tensorcore-5th-generation/major-ness-supported-by-strides#tcgen05-stride-dimension-byte-offset"><span>Stride dimension byte offset</span></a>)</p></td>
</tr>
<tr>
<td><p>46-48</p></td>
<td><p>3</p></td>
<td><p>Fixed constant value of 0b001</p></td>
</tr>
<tr>
<td><p>49-51</p></td>
<td><p>3</p></td>
<td><p>Matrix base offset</p></td>
</tr>
<tr>
<td><p>52</p></td>
<td><p>1</p></td>
<td><p>Leading dimension stride mode:
- 0: byte offset relative
- 1: byte address absolute</p></td>
</tr>
<tr>
<td><p>53-60</p></td>
<td><p>8</p></td>
<td><p>Fixed constant value of 0xb00000000</p></td>
</tr>
<tr>
<td><p>61-63</p></td>
<td><p>3</p></td>
<td>
<p>Specifies the swizzling mode to be used:
0. No swizzling
1. 128-Byte with 32B atomic swizzling
2. 128-Byte swizzling
4. 64-Byte swizzling
6. 32-Byte swizzling</p>
<p>Note: Values 3, 5 and 7 are invalid</p>
</td>
</tr>
</tbody>
</table></div>



where matrix-descriptor-encode(x) = (x & 0x3FFFF) &gt;&gt; 4

The value of base offset is 0 when the repeating pattern of the specified swizzling mode
starts as per shown in [Table 41](/ptx/instruction-set/#tcgen05-start-addr-swizzle-mode).

| Swizzling mode   | Starting address of the repeating pattern |
|------------------|-------------------------------------------|
| 128-Byte swizzle | 1024-Byte boundary                        |
| 64-Byte swizzle  | 512-Byte boundary                         |
| 32-Byte swizzle  | 256-Byte boundary                         |

Table 41 Starting address of repeating pattern for various swizzling modes {#tcgen05-start-addr-swizzle-mode}

Otherwise, the base offset must be a non-zero value, computed using the following formula:
`base offset = (pattern start addr >> 0x7) & 0x7`

The following must be 16-byte aligned:

1.  Matrix start address

2.  Leading dimension byte offset

3.  Stride dimension byte offset

### 9.7.16.4.1.1. Target ISA Note {#tcgen05-shared-memory-descriptor-target-isa-note}

- The byte address mode for the leading dimension stride is supported on `sm_103a`.

## 9.7.16.4.2. Instruction descriptor {#tcgen05-instruction-descriptor}

The instruction descriptor describes the shapes, types and other details of all the matrices
and the matrix-multiplication-and-accumulation operation. It is a 32-bit value in registers
and the exact layout is dependent on the MMA-Kind:



<div v-pre class="ptx-html-table"><table id="tcgen05-instuction-desc-kind-tf32-f16-f8f6f4">
<caption>
<span>Table 42 </span><span>Instruction descriptor format for .kind::tf32, .kind::f16, .kind::f8f6f4 and .kind::i8</span>
</caption>
<colgroup>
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
<th rowspan="2"><p>Bits</p></th>
<th rowspan="2">
<p>Size</p>
<p>(bits)</p>
</th>
<th rowspan="2"><p>Description</p></th>
<th colspan="4"><p>Values</p></th>
</tr>
<tr>
<th><p>.kind::tf32</p></th>
<th><p>.kind::f16</p></th>
<th><p>.kind::f8f6f4</p></th>
<th><p>.kind::i8</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0-1</p></td>
<td><p>2</p></td>
<td><p><a href="/ptx/instruction-set/tensorcore-5th-generation/tensorcore-5th-generation-matrix-multiply-and-accumulate-operations#tcgen05-sparse-matrices-sparsity-selector"><span>Sparsity selector</span></a>,
if Sparsity is enabled</p></td>
<td colspan="4"><p>0-3</p></td>
</tr>
<tr>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>Sparsity</p></td>
<td colspan="4">
<p>Dense = 0</p>
<p>Sparse = 1</p>
</td>
</tr>
<tr>
<td><p>3</p></td>
<td><p>1</p></td>
<td><p>Saturate for integer types</p></td>
<td colspan="3"><p>0 (NA)</p></td>
<td><p>No Saturate = 0
Saturate = 1</p></td>
</tr>
<tr>
<td><p>4-5</p></td>
<td><p>2</p></td>
<td><p>dtype (Matrix D type)</p></td>
<td><p>F32 = 1</p></td>
<td colspan="2"><p>F16 = 0
F32 = 1</p></td>
<td><p>S32 = 2</p></td>
</tr>
<tr>
<td><p>6</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td colspan="4"><p>0</p></td>
</tr>
<tr>
<td><p>7-9</p></td>
<td><p>3</p></td>
<td><p>atype (Matrix A type)</p></td>
<td rowspan="2"><p>TF32 = 2</p></td>
<td rowspan="2">
<p>F16 = 0</p>
<p>BF16 = 1</p>
</td>
<td rowspan="2"><p>E4M3 = 0
E5M2 = 1
E2M3 = 3
E3M2 = 4
E2M1 = 5</p></td>
<td rowspan="2">
<p>Unsigned 8b = 0</p>
<p>Signed 8b = 1</p>
</td>
</tr>
<tr>
<td><p>10-12</p></td>
<td><p>3</p></td>
<td><p>btype (Matrix B type)</p></td>
</tr>
<tr>
<td><p>13</p></td>
<td><p>1</p></td>
<td><p>Negate A Matrix</p></td>
<td colspan="3" rowspan="2">
<p>No Negate = 0</p>
<p>Negate = 1</p>
</td>
<td rowspan="2"><p>No Negate = 0</p></td>
</tr>
<tr>
<td><p>14</p></td>
<td><p>1</p></td>
<td><p>Negate B Matrix</p></td>
</tr>
<tr>
<td><p>15</p></td>
<td><p>1</p></td>
<td><p>Transpose A Matrix</p></td>
<td colspan="4" rowspan="2">
<p>No Transpose = 0</p>
<p>Transpose = 1</p>
</td>
</tr>
<tr>
<td><p>16</p></td>
<td><p>1</p></td>
<td><p>Transpose B Matrix</p></td>
</tr>
<tr>
<td><p>17-22</p></td>
<td><p>6</p></td>
<td><p>N, Dimension of Matrix B
(3 LSBs not included)</p></td>
<td colspan="4"><p>N &gt;&gt; 3</p></td>
</tr>
<tr>
<td><p>23</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td colspan="4"><p>0</p></td>
</tr>
<tr>
<td><p>24-28</p></td>
<td><p>5</p></td>
<td><p>M, Dimension of Matrix A
(4 LSBs not included)</p></td>
<td colspan="4"><p>M &gt;&gt; 4</p></td>
</tr>
<tr>
<td><p>29</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td colspan="4"><p>0</p></td>
</tr>
<tr>
<td><p>30-31</p></td>
<td><p>2</p></td>
<td><p>Maximum shift while attempting
B matrix -reuse in <code>.ws</code></p></td>
<td colspan="4"><p>no shift = 0
maximum shift of 8 = 1
maximum shift of 16 = 2
maximum shift of 32 = 3</p></td>
</tr>
</tbody>
</table></div>





<div v-pre class="ptx-html-table"><table id="tcgen05-instuction-desc-kind-mxf8f6f4">
<caption>
<span>Table 43 </span><span>Instruction descriptor format for .kind::mxf8f6f4</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th rowspan="2"><p>Bits</p></th>
<th rowspan="2">
<p>Size</p>
<p>(bits)</p>
</th>
<th rowspan="2"><p>Description</p></th>
<th><p>Values</p></th>
</tr>
<tr>
<th><p>.kind::mxf8f6f4</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0-1</p></td>
<td><p>2</p></td>
<td><p>Reserved</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>Sparsity</p></td>
<td>
<p>Dense = 0</p>
<p>Sparse = 1</p>
</td>
</tr>
<tr>
<td><p>3</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td><p>4-5</p></td>
<td><p>2</p></td>
<td><p><a href="/ptx/instruction-set/tensorcore-5th-generation/tensorcore-5th-generation-matrix-multiply-and-accumulate-operations#tcgen05-mma-scale-factor-b"><span>Matrix B Scale Factor Data ID</span></a></p></td>
<td><p>0-3</p></td>
</tr>
<tr>
<td><p>6</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td><p>7-9</p></td>
<td><p>3</p></td>
<td><p>atype (Matrix A type)</p></td>
<td rowspan="2"><p>E4M3 = 0
E5M2 = 1
E2M3 = 3
E3M2 = 4
E2M1 = 5</p></td>
</tr>
<tr>
<td><p>10-12</p></td>
<td><p>3</p></td>
<td><p>btype (Matrix B type)</p></td>
</tr>
<tr>
<td><p>13</p></td>
<td><p>1</p></td>
<td><p>Negate A Matrix</p></td>
<td rowspan="2">
<p>No Negate = 0</p>
<p>Negate = 1</p>
</td>
</tr>
<tr>
<td><p>14</p></td>
<td><p>1</p></td>
<td><p>Negate B Matrix</p></td>
</tr>
<tr>
<td><p>15</p></td>
<td><p>1</p></td>
<td><p>Transpose A Matrix</p></td>
<td rowspan="2">
<p>No Transpose = 0</p>
<p>Transpose = 1</p>
</td>
</tr>
<tr>
<td><p>16</p></td>
<td><p>1</p></td>
<td><p>Transpose B Matrix</p></td>
</tr>
<tr>
<td><p>17-22</p></td>
<td><p>6</p></td>
<td><p>N, Dimension of Matrix B
(3 LSBs not included)</p></td>
<td><p>N &gt;&gt; 3</p></td>
</tr>
<tr>
<td><p>23</p></td>
<td><p>1</p></td>
<td><p>Scale Matrix Type, for both scale_A /
scale_B</p></td>
<td><p>UE8M0 = 1</p></td>
</tr>
<tr>
<td><p>24-26</p></td>
<td><p>3</p></td>
<td><p>Reserved</p></td>
<td><p>0</p></td>
</tr>
<tr>
<td><p>27-28</p></td>
<td><p>2</p></td>
<td><p>M, Dimension of Matrix A
(7 LSBs not included)</p></td>
<td><p>M &gt;&gt; 7</p></td>
</tr>
<tr>
<td><p>29-30</p></td>
<td><p>2</p></td>
<td><p><a href="/ptx/instruction-set/tensorcore-5th-generation/tensorcore-5th-generation-matrix-multiply-and-accumulate-operations#tcgen05-mma-scale-factor-a"><span>Matrix A Scale Factor Data ID</span></a></p></td>
<td><p>0-3</p></td>
</tr>
<tr>
<td><p>31</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td><p>0</p></td>
</tr>
</tbody>
</table></div>





<div v-pre class="ptx-html-table"><table id="tcgen05-instuction-desc-kind-mxf4-mxf4nvf4">
<caption>
<span>Table 44 </span><span>Instruction descriptor format for .kind::mxf4 and .kind::mxf4nvf4</span>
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
<th rowspan="2"><p>Bits</p></th>
<th rowspan="2">
<p>Size</p>
<p>(bits)</p>
</th>
<th rowspan="2"><p>Description</p></th>
<th colspan="2"><p>Values</p></th>
</tr>
<tr>
<th><p>.kind::mxf4</p></th>
<th><p>.kind::mxf4nvf4</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0-1</p></td>
<td><p>2</p></td>
<td><p>Reserved</p></td>
<td colspan="2"><p>0</p></td>
</tr>
<tr>
<td><p>2</p></td>
<td><p>1</p></td>
<td><p>Sparsity</p></td>
<td colspan="2">
<p>Dense = 0</p>
<p>Sparse = 1</p>
</td>
</tr>
<tr>
<td><p>3</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td colspan="2"><p>0</p></td>
</tr>
<tr>
<td><p>4-5</p></td>
<td><p>2</p></td>
<td><p><a href="/ptx/instruction-set/tensorcore-5th-generation/tensorcore-5th-generation-matrix-multiply-and-accumulate-operations#tcgen05-mma-scale-factor-b"><span>Matrix B Scale Factor Data ID</span></a></p></td>
<td colspan="2"><p>0 or 2</p></td>
</tr>
<tr>
<td><p>6</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td colspan="2"><p>0</p></td>
</tr>
<tr>
<td><p>7-9</p></td>
<td><p>3</p></td>
<td><p>atype (Matrix A type)</p></td>
<td colspan="2" rowspan="2"><p>E2M1 = 1</p></td>
</tr>
<tr>
<td><p>10-11</p></td>
<td><p>2</p></td>
<td><p>btype (Matrix B type)</p></td>
</tr>
<tr>
<td><p>12</p></td>
<td><p>1</p></td>
<td><p>Reserved</p></td>
<td colspan="2"><p>0</p></td>
</tr>
<tr>
<td><p>13</p></td>
<td><p>1</p></td>
<td><p>Negate A Matrix</p></td>
<td colspan="2" rowspan="2">
<p>No Negate = 0</p>
<p>Negate = 1</p>
</td>
</tr>
<tr>
<td><p>14</p></td>
<td><p>1</p></td>
<td><p>Negate B Matrix</p></td>
</tr>
<tr>
<td><p>15</p></td>
<td><p>1</p></td>
<td><p>Transpose A Matrix</p></td>
<td colspan="2" rowspan="2"><p>No Transpose = 0</p></td>
</tr>
<tr>
<td><p>16</p></td>
<td><p>1</p></td>
<td><p>Transpose B Matrix</p></td>
</tr>
<tr>
<td><p>17-22</p></td>
<td><p>6</p></td>
<td><p>N, Dimension of Matrix B
(3 LSBs not included)</p></td>
<td colspan="2"><p>N &gt;&gt; 3</p></td>
</tr>
<tr>
<td><p>23</p></td>
<td><p>1</p></td>
<td><p>Scale Matrix Type, for both scale_A /
scale_B</p></td>
<td><p>UE8M0 = 1</p></td>
<td><p>UE4M3 = 0
UE8M0 = 1</p></td>
</tr>
<tr>
<td><p>24-26</p></td>
<td><p>3</p></td>
<td><p>Reserved</p></td>
<td colspan="2"><p>0</p></td>
</tr>
<tr>
<td><p>27-28</p></td>
<td><p>2</p></td>
<td><p>M, Dimension of Matrix A
(7 LSBs not included)</p></td>
<td colspan="2"><p>M &gt;&gt; 7</p></td>
</tr>
<tr>
<td><p>29-30</p></td>
<td><p>2</p></td>
<td><p><a href="/ptx/instruction-set/tensorcore-5th-generation/tensorcore-5th-generation-matrix-multiply-and-accumulate-operations#tcgen05-mma-scale-factor-a"><span>Matrix A Scale Factor Data ID</span></a></p></td>
<td colspan="2"><p>0 or 2</p></td>
</tr>
<tr>
<td><p>31</p></td>
<td><p>1</p></td>
<td><p>K Dimension</p></td>
<td colspan="2">
<p>(Dense K=64 / Sparse K=128) = 0</p>
<p>(Dense K=96) = 1</p>
</td>
</tr>
</tbody>
</table></div>



## 9.7.16.4.3. Zero-Column Mask Descriptor {#tcgen05-zero-column-mask-descriptor}

The zero-column mask descriptor is used to generate a mask that specifies which columns of
`B` matrix will have zero value for the MMA operation regardless of the values present in
the shared memory. The total size of the generated mask is N-bits.

A 0-bit in the mask specifies that values of the corresponding column in matrix `B` should
be used for the MMA operation. A 1-bit in the mask specifies 0s must be used for the entire
column for the MMA operation.

The zero-column mask descriptor is a 64-bit value in registers with the following layout:



<div v-pre class="ptx-html-table"><table id="tcgen05-zero-column-mask-desc">
<caption>
<span>Table 45 </span><span>Zero-Column Mask descriptor layout</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Bits</p></th>
<th><p>Size (bits)</p></th>
<th><p>Field Name</p></th>
<th><p>Description</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>0-7</p></td>
<td><p>8</p></td>
<td><p>Start Count 0 (sc0)</p></td>
<td rowspan="4">
<p>Specifies the LSBs that must be skipped</p>
<p>for sub-mask mask-i</p>
</td>
</tr>
<tr>
<td><p>8-15</p></td>
<td><p>8</p></td>
<td><p>Start Count 1 (sc1)</p></td>
</tr>
<tr>
<td><p>16-23</p></td>
<td><p>8</p></td>
<td><p>Start Count 2 (sc2)</p></td>
</tr>
<tr>
<td><p>24-31</p></td>
<td><p>8</p></td>
<td><p>Start Count 3 (sc3)</p></td>
</tr>
<tr>
<td><p>32</p></td>
<td><p>1</p></td>
<td><p>First Span 0 (fs0)</p></td>
<td rowspan="4">
<p>Specifies the starting value for</p>
<p>sub-mask mask-i</p>
</td>
</tr>
<tr>
<td><p>33</p></td>
<td><p>1</p></td>
<td><p>First Span 1 (fs1)</p></td>
</tr>
<tr>
<td><p>34</p></td>
<td><p>1</p></td>
<td><p>First Span 2 (fs2)</p></td>
</tr>
<tr>
<td><p>35</p></td>
<td><p>1</p></td>
<td><p>First Span 3 (fs3)</p></td>
</tr>
<tr>
<td><p>36-38</p></td>
<td><p>3</p></td>
<td><p>Reserved</p></td>
<td></td>
</tr>
<tr>
<td><p>39</p></td>
<td><p>1</p></td>
<td><p>Non-Zero Mask</p></td>
<td><p>Value 0 indicates generated mask will have all 0s
Value 1 indicates the mask has to be generated</p></td>
</tr>
<tr>
<td><p>40-47</p></td>
<td><p>8</p></td>
<td><p>Skip Span</p></td>
<td><p>(Count of consecutive columns where B matrix is used) - 1</p></td>
</tr>
<tr>
<td><p>48-55</p></td>
<td><p>8</p></td>
<td><p>Use Span</p></td>
<td><p>(Count of consecutive columns where 0s ar used) - 1</p></td>
</tr>
<tr>
<td><p>56-61</p></td>
<td><p>6</p></td>
<td><p>Column Shift</p></td>
<td><p>Shifts column by specified amount.
Thus allows MMA on non-0 starting column.
Max shift amount = 16 for M=32
Max shift amount = 32 otherwise</p></td>
</tr>
</tbody>
</table></div>



The zero-column mask is made up of one or more sub-mask depending on M, as shown in the table:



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
<th><p>M</p></th>
<th><p>Zero-Column Mask breakup</p></th>
<th><p>Sub-masks</p></th>
<th><p>First Span used</p></th>
<th><p>Start Column used</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>128</p></td>
<td><p>Single sub-mask of size N-bits</p></td>
<td><p>mask0</p></td>
<td><p>fs0</p></td>
<td><p>sc0</p></td>
</tr>
<tr>
<td><p>64</p></td>
<td><p>Two sub-masks, each with size of N/2 bits</p></td>
<td><p>mask0, mask1</p></td>
<td><p>fs0, fs1</p></td>
<td><p>sc0, sc1</p></td>
</tr>
<tr>
<td><p>32</p></td>
<td><p>Four sub-masks, each with size of N/4 bits</p></td>
<td><p>mask0, mask1
mask2, mask3</p></td>
<td><p>fs0, fs1, fs2,
fs3</p></td>
<td><p>sc0, sc1, sc2,
sc3</p></td>
</tr>
</tbody>
</table></div>



The following table shows the coverage of the sub-masks across N-dimension:



<div v-pre class="ptx-html-table"><table>
<colgroup>
<col/>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th rowspan="2"><p>Sub-mask</p></th>
<th colspan="3"><p>M</p></th>
</tr>
<tr>
<th><p>128</p></th>
<th><p>64</p></th>
<th><p>32</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>mask0</p></td>
<td><p>Columns [0, N-1]</p></td>
<td><p>Columns [0, N/2-1]</p></td>
<td><p>Columns [0, N/4-1]</p></td>
</tr>
<tr>
<td><p>mask1</p></td>
<td><p>–</p></td>
<td><p>Columns [N/2, N-1]</p></td>
<td><p>Columns [N/4, N/2-1]</p></td>
</tr>
<tr>
<td><p>mask2</p></td>
<td><p>–</p></td>
<td><p>–</p></td>
<td><p>Columns [N/2, (N/4*3)-1]</p></td>
</tr>
<tr>
<td><p>mask3</p></td>
<td><p>–</p></td>
<td><p>–</p></td>
<td><p>Columns [(N/4*3), N-1]</p></td>
</tr>
</tbody>
</table></div>



The following examples shows zero-column mask descriptor and their corresponding mask generated:

1.  Example 1: M = 128

    Input zero-column mask descriptor:

    | Start count  | First span   | Non-Zero Mask | Skip Span | Use Span | Shift |
    |--------------|--------------|---------------|-----------|----------|-------|
    | &#123;0, 0, 0, 0&#125; | &#123;0, 0, 0, 0&#125; | 0             | 4         | 3        | 0     |

    Output zero-column mask: 0x0.

    As Non-Zero Mask field is 0, the mask is 0x0. All the columns of the matrix `B` will be used
    for the MMA operation.

2.  Example 2: M = 128

    Input zero-column mask descriptor:

    | Start count  | First span   | Non-Zero Mask | Skip Span | Use Span | Shift |
    |--------------|--------------|---------------|-----------|----------|-------|
    | &#123;-, -, -, 0&#125; | &#123;-, -, -, 0&#125; | 1             | 2         | 3        | 0     |

    Output mask0: 0b … 111 0000 111 0000 (size = N)

3.  Example 3: M = 64

    Input zero-column mask descriptor:

    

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
<th><p>Start count
{.., sc1, sc0}</p></th>
<th><p>First span
{.., fs1, fs0}</p></th>
<th><p>Non-Zero Mask</p></th>
<th><p>Skip Span</p></th>
<th><p>Use Span</p></th>
<th><p>Shift</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>{-, -, 0, 0}</p></td>
<td><p>{-, -, 0, 1}</p></td>
<td><p>1</p></td>
<td><p>2</p></td>
<td><p>3</p></td>
<td><p>0</p></td>
</tr>
</tbody>
</table></div>



    Output mask0: 0b … 111 0000 111 0000 111

    Output masl1: 0b … 0000 111 0000 111 0000

4.  Example 4: M = 32

    Input zero-column mask descriptor:

    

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
<th><p>Start count
{sc3, sc2, sc1, sc0}</p></th>
<th><p>First span
{fs3, fs2, fs1, fs0}</p></th>
<th><p>Non-Zero Mask</p></th>
<th><p>Skip Span</p></th>
<th><p>Use Span</p></th>
<th><p>Shift</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>{1, 2, 1, 0}</p></td>
<td><p>{0, 0, 1, 1}</p></td>
<td><p>1</p></td>
<td><p>2</p></td>
<td><p>3</p></td>
<td><p>2</p></td>
</tr>
</tbody>
</table></div>



    Output mask0: 0b … 0000 111 0000 111

    Output mask1: 0b … 0000 111 0000 11

    Output mask2: 0b … 111 0000 111 00

    Output mask3: 0b … 111 0000 111 000

    If N = 128 then `B` Matrix with columns from 2 to 129 will be used for the MMA operation,
    due to the shift of 2.


---

← [Major-ness supported by Strides](/ptx/instruction-set/tensorcore-5th-generation/major-ness-supported-by-strides) &nbsp; | &nbsp; [Issue Granularity](/ptx/instruction-set/tensorcore-5th-generation/issue-granularity) →
