---
title: "Stack Manipulation Instructions"
outline: [2, 4]
---

# 9.7.17. Stack Manipulation Instructions {#stack-manipulation-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#stack-manipulation-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

The stack manipulation instructions can be used to dynamically allocate and deallocate memory on the
stack frame of the current function.

The stack manipulation instrucitons are:

- `stacksave`

- `stackrestore`

- `alloca`

**Instructions in this family (each linked to its own page):**

- [9.7.17.1 Stack Manipulation Instructions: stacksave](/ptx/instruction-set/stack-manipulation/stacksave)
- [9.7.17.2 Stack Manipulation Instructions: stackrestore](/ptx/instruction-set/stack-manipulation/stackrestore)
- [9.7.17.3 Stack Manipulation Instructions: alloca](/ptx/instruction-set/stack-manipulation/alloca)


---

← [TensorCore 5th Generation Async Synchronization Operations](/ptx/instruction-set/tensorcore-5th-generation/tensorcore-5th-generation-async-synchronization-operations) &nbsp; | &nbsp; [Stack Manipulation Instructions: stacksave](/ptx/instruction-set/stack-manipulation/stacksave) →
