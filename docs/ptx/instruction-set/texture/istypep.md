---
title: "Texture Instructions: istypep"
outline: [2, 4]
---

# 9.7.10.6. Texture Instructions: istypep {#texture-instructions-istypep}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#texture-instructions-istypep" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

`istypep`

Query whether a register points to an opaque variable of a specified type.

Syntax

``` ptx
istypep.type   p, a;  // result is .pred

.type = { .texref, .samplerref, .surfref };
```

Description

Write predicate register `p` with 1 if register `a` points to an opaque variable of the
specified type, and with 0 otherwise. Destination `p` has type `.pred`; the source address
operand must be of type `.u64`.

PTX ISA Notes

Introduced in PTX ISA version 4.0.

Target ISA Notes

istypep requires `sm_30` or higher.

Examples

``` ptx
istypep.texref istex, tptr;
istypep.samplerref issampler, sptr;
istypep.surfref issurface, surfptr;
```


---

← [Texture Instructions: txq](/ptx/instruction-set/texture/txq) &nbsp; | &nbsp; [Surface Instructions](/ptx/instruction-set/surface/) →
