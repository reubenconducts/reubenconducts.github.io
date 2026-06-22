---
title: "Texture Instructions"
outline: [2, 4]
---

# 9.7.10. Texture Instructions {#texture-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#texture-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

This section describes PTX instructions for accessing textures and samplers. PTX supports the
following operations on texture and sampler descriptors:

- Static initialization of texture and sampler descriptors.

- Module-scope and per-entry scope definitions of texture and sampler descriptors.

- Ability to query fields within texture and sampler descriptors.

**Instructions in this family (each linked to its own page):**

- [9.7.10.1 Texturing Modes](/ptx/instruction-set/texture/texturing-modes)
- [9.7.10.2 Mipmaps](/ptx/instruction-set/texture/mipmaps)
- [9.7.10.3 Texture Instructions: tex](/ptx/instruction-set/texture/tex)
- [9.7.10.4 Texture Instructions: tld4](/ptx/instruction-set/texture/tld4)
- [9.7.10.5 Texture Instructions: txq](/ptx/instruction-set/texture/txq)
- [9.7.10.6 Texture Instructions: istypep](/ptx/instruction-set/texture/istypep)


---

← [Data Movement and Conversion Instructions: tensormap.replace](/ptx/instruction-set/data-movement-and-conversion/tensormap-replace) &nbsp; | &nbsp; [Texturing Modes](/ptx/instruction-set/texture/texturing-modes) →
