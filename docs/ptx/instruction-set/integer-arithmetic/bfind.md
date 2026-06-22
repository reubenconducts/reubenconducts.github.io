---
title: "Integer Arithmetic Instructions: bfind"
outline: [2, 4]
---

# 9.7.1.16. Integer Arithmetic Instructions: bfind {#integer-arithmetic-instructions-bfind}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-bfind" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`bfind`

Find most significant non-sign bit.

Syntax

``` ptx
bfind.type           d, a;
bfind.shiftamt.type  d, a;

.type = { .u32, .u64,
          .s32, .s64 };
```

Description

Find the bit position of the most significant non-sign bit in `a` and place the result in
`d`. Operand `a` has the instruction type, and destination `d` has type `.u32`. For unsigned
integers, `bfind` returns the bit position of the most significant `1`. For signed integers,
`bfind` returns the bit position of the most significant `0` for negative inputs and the most
significant `1` for non-negative inputs.

If `.shiftamt` is specified, `bfind` returns the shift amount needed to left-shift the found bit
into the most-significant bit position.

`bfind` returns `0xffffffff` if no non-sign bit is found.

Semantics

``` ptx
msb = (.type==.u32 || .type==.s32) ? 31 : 63;
// negate negative signed inputs
if ( (.type==.s32 || .type==.s64) && (a & (1<<msb)) ) {
    a = ~a;
}
.u32  d = 0xffffffff;
for (.s32 i=msb; i>=0; i--) {
    if (a & (1<<i))  { d = i; break; }
}
if (.shiftamt && d != 0xffffffff)  { d = msb - d; }
```

PTX ISA Notes

Introduced in PTX ISA version 2.0.

Target ISA Notes

`bfind` requires `sm_20` or higher.

Examples

``` ptx
bfind.u32  d, a;
bfind.shiftamt.s64  cnt, X;  // cnt is .u32
```


---

← [Integer Arithmetic Instructions: clz](/ptx/instruction-set/integer-arithmetic/clz) &nbsp; | &nbsp; [Integer Arithmetic Instructions: fns](/ptx/instruction-set/integer-arithmetic/fns) →
