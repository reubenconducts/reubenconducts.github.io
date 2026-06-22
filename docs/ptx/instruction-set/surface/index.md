---
title: "Surface Instructions"
outline: [2, 4]
---

# 9.7.11. Surface Instructions {#surface-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#surface-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

This section describes PTX instructions for accessing surfaces. PTX supports the following
operations on surface descriptors:

- Static initialization of surface descriptors.

- Module-scope and per-entry scope definitions of surface descriptors.

- Ability to query fields within surface descriptors.

These instructions provide access to surface memory.

- `suld`

- `sust`

- `sured`

- `suq`

**Instructions in this family (each linked to its own page):**

- [9.7.11.1 Surface Instructions: suld](/ptx/instruction-set/surface/suld)
- [9.7.11.2 Surface Instructions: sust](/ptx/instruction-set/surface/sust)
- [9.7.11.3 Surface Instructions: sured](/ptx/instruction-set/surface/sured)
- [9.7.11.4 Surface Instructions: suq](/ptx/instruction-set/surface/suq)


---

← [Texture Instructions: istypep](/ptx/instruction-set/texture/istypep) &nbsp; | &nbsp; [Surface Instructions: suld](/ptx/instruction-set/surface/suld) →
