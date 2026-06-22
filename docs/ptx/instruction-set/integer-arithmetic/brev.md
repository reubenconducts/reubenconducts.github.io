---
title: "Integer Arithmetic Instructions: brev"
outline: [2, 4]
---

# 9.7.1.18. Integer Arithmetic Instructions: brev {#integer-arithmetic-instructions-brev}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-brev" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`brev`

Bit reverse.

Syntax

``` ptx
brev.type  d, a;

.type = { .b32, .b64 };
```

Description

Perform bitwise reversal of input.

Semantics

``` ptx
msb = (.type==.b32) ? 31 : 63;

for (i=0; i<=msb; i++) {
    d[i] = a[msb-i];
}
```

PTX ISA Notes

Introduced in PTX ISA version 2.0.

Target ISA Notes

`brev` requires `sm_20` or higher.

Examples

``` ptx
brev.b32  d, a;
```


---

← [Integer Arithmetic Instructions: fns](/ptx/instruction-set/integer-arithmetic/fns) &nbsp; | &nbsp; [Integer Arithmetic Instructions: bfe](/ptx/instruction-set/integer-arithmetic/bfe) →
