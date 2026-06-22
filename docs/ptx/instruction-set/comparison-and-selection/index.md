---
title: "Comparison and Selection Instructions"
outline: [2, 4]
---

# 9.7.6. Comparison and Selection Instructions {#comparison-and-selection-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#comparison-and-selection-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The comparison select instructions are:

- `set`

- `setp`

- `selp`

- `slct`

As with single-precision floating-point instructions, the `set`, `setp`, and `slct`
instructions support subnormal numbers for `sm_20` and higher targets and flush single-precision
subnormal inputs to sign-preserving zero for `sm_1x` targets. The optional `.ftz` modifier
provides backward compatibility with `sm_1x` targets by flushing subnormal inputs and results to
sign-preserving zero regardless of the target architecture.

**Instructions in this family (each linked to its own page):**

- [9.7.6.1 Comparison and Selection Instructions: set](/ptx/instruction-set/comparison-and-selection/set)
- [9.7.6.2 Comparison and Selection Instructions: setp](/ptx/instruction-set/comparison-and-selection/setp)
- [9.7.6.3 Comparison and Selection Instructions: selp](/ptx/instruction-set/comparison-and-selection/selp)
- [9.7.6.4 Comparison and Selection Instructions: slct](/ptx/instruction-set/comparison-and-selection/slct)


---

← [Mixed Precision Floating Point Instructions: fma](/ptx/instruction-set/mixed-precision-floating-point/fma) &nbsp; | &nbsp; [Comparison and Selection Instructions: set](/ptx/instruction-set/comparison-and-selection/set) →
