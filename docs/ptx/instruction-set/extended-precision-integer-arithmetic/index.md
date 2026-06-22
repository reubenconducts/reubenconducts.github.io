---
title: "Extended-Precision Integer Arithmetic Instructions"
outline: [2, 4]
---

# 9.7.2. Extended-Precision Integer Arithmetic Instructions {#extended-precision-integer-arithmetic-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#extended-precision-integer-arithmetic-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

Instructions `add.cc`, `addc`, `sub.cc`, `subc`, `mad.cc` and `madc` reference an
implicitly specified condition code register (`CC`) having a single carry flag bit (`CC.CF`)
holding carry-in/carry-out or borrow-in/borrow-out. These instructions support extended-precision
integer addition, subtraction, and multiplication. No other instructions access the condition code,
and there is no support for setting, clearing, or testing the condition code. The condition code
register is not preserved across calls and is mainly intended for use in straight-line code
sequences for computing extended-precision integer addition, subtraction, and multiplication.

The extended-precision arithmetic instructions are:

- `add.cc`, `addc`

- `sub.cc`, `subc`

- `mad.cc`, `madc`

**Instructions in this family (each linked to its own page):**

- [9.7.2.1 Extended-Precision Arithmetic Instructions: add.cc](/ptx/instruction-set/extended-precision-integer-arithmetic/add-cc)
- [9.7.2.2 Extended-Precision Arithmetic Instructions: addc](/ptx/instruction-set/extended-precision-integer-arithmetic/addc)
- [9.7.2.3 Extended-Precision Arithmetic Instructions: sub.cc](/ptx/instruction-set/extended-precision-integer-arithmetic/sub-cc)
- [9.7.2.4 Extended-Precision Arithmetic Instructions: subc](/ptx/instruction-set/extended-precision-integer-arithmetic/subc)
- [9.7.2.5 Extended-Precision Arithmetic Instructions: mad.cc](/ptx/instruction-set/extended-precision-integer-arithmetic/mad-cc)
- [9.7.2.6 Extended-Precision Arithmetic Instructions: madc](/ptx/instruction-set/extended-precision-integer-arithmetic/madc)


---

← [Integer Arithmetic Instructions: dp2a](/ptx/instruction-set/integer-arithmetic/dp2a) &nbsp; | &nbsp; [Extended-Precision Arithmetic Instructions: add.cc](/ptx/instruction-set/extended-precision-integer-arithmetic/add-cc) →
