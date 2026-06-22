---
title: "Data Movement and Conversion Instructions"
outline: [2, 4]
---

# 9.7.9. Data Movement and Conversion Instructions {#data-movement-and-conversion-instructions}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

These instructions copy data from place to place, and from state space to state space, possibly
converting it from one format to another. `mov`, `ld`, `ldu`, and `st` operate on both
scalar and vector types. The `isspacep` instruction is provided to query whether a generic address
falls within a particular state space window. The `cvta` instruction converts addresses between
`generic` and `const`, `global`, `local`, or `shared` state spaces.

Instructions `ld`, `st`, `suld`, and `sust` support optional cache operations.

The Data Movement and Conversion Instructions are:

- `mov`

- `shfl.sync`

- `prmt`

- `ld`

- `ldu`

- `st`

- `st.async`

- `st.bulk`

- `multimem.ld_reduce`, `multimem.st`, `multimem.red`

- `prefetch`, `prefetchu`

- `isspacep`

- `cvta`

- `cvt`

- `cvt.pack`

- `cp.async`

- `cp.async.commit_group`

- `cp.async.wait_group`, `cp.async.wait_all`

- `cp.async.bulk`

- `cp.reduce.async.bulk`

- `cp.async.bulk.prefetch`

- `multimem.cp.async.bulk`

- `multimem.cp.reduce.async.bulk`

- `cp.async.bulk.tensor`

- `cp.reduce.async.bulk.tensor`

- `cp.async.bulk.prefetch.tensor`

- `cp.async.bulk.commit_group`

- `cp.async.bulk.wait_group`

- `tensormap.replace`

**Instructions in this family (each linked to its own page):**

- [9.7.9.1 Cache Operators](/ptx/instruction-set/data-movement-and-conversion/cache-operators)
- [9.7.9.2 Cache Eviction Priority Hints](/ptx/instruction-set/data-movement-and-conversion/cache-eviction-priority-hints)
- [9.7.9.3 Data Movement and Conversion Instructions: mov](/ptx/instruction-set/data-movement-and-conversion/mov)
- [9.7.9.4 Data Movement and Conversion Instructions: mov](/ptx/instruction-set/data-movement-and-conversion/mov-2)
- [9.7.9.5 Data Movement and Conversion Instructions: shfl (deprecated)](/ptx/instruction-set/data-movement-and-conversion/shfl)
- [9.7.9.6 Data Movement and Conversion Instructions: shfl.sync](/ptx/instruction-set/data-movement-and-conversion/shfl-sync)
- [9.7.9.7 Data Movement and Conversion Instructions: prmt](/ptx/instruction-set/data-movement-and-conversion/prmt)
- [9.7.9.8 Data Movement and Conversion Instructions: ld](/ptx/instruction-set/data-movement-and-conversion/ld)
- [9.7.9.9 Data Movement and Conversion Instructions: ld.global.nc](/ptx/instruction-set/data-movement-and-conversion/ld-global-nc)
- [9.7.9.10 Data Movement and Conversion Instructions: ldu](/ptx/instruction-set/data-movement-and-conversion/ldu)
- [9.7.9.11 Data Movement and Conversion Instructions: st](/ptx/instruction-set/data-movement-and-conversion/st)
- [9.7.9.12 Data Movement and Conversion Instructions: st.async](/ptx/instruction-set/data-movement-and-conversion/st-async)
- [9.7.9.13 Data Movement and Conversion Instructions: st.bulk](/ptx/instruction-set/data-movement-and-conversion/st-bulk)
- [9.7.9.14 Data Movement and Conversion Instructions: multimem.ld_reduce, multimem.st, multimem.red](/ptx/instruction-set/data-movement-and-conversion/multimem-red)
- [9.7.9.15 Data Movement and Conversion Instructions: prefetch, prefetchu](/ptx/instruction-set/data-movement-and-conversion/prefetchu)
- [9.7.9.16 Data Movement and Conversion Instructions: applypriority](/ptx/instruction-set/data-movement-and-conversion/applypriority)
- [9.7.9.17 Data Movement and Conversion Instructions: discard](/ptx/instruction-set/data-movement-and-conversion/discard)
- [9.7.9.18 Data Movement and Conversion Instructions: createpolicy](/ptx/instruction-set/data-movement-and-conversion/createpolicy)
- [9.7.9.19 Data Movement and Conversion Instructions: isspacep](/ptx/instruction-set/data-movement-and-conversion/isspacep)
- [9.7.9.20 Data Movement and Conversion Instructions: cvta](/ptx/instruction-set/data-movement-and-conversion/cvta)
- [9.7.9.21 Data Movement and Conversion Instructions: cvt](/ptx/instruction-set/data-movement-and-conversion/cvt)
- [9.7.9.22 Data Movement and Conversion Instructions: cvt.pack](/ptx/instruction-set/data-movement-and-conversion/cvt-pack)
- [9.7.9.23 Data Movement and Conversion Instructions: mapa](/ptx/instruction-set/data-movement-and-conversion/mapa)
- [9.7.9.24 Data Movement and Conversion Instructions: getctarank](/ptx/instruction-set/data-movement-and-conversion/getctarank)
- [9.7.9.25 Data Movement and Conversion Instructions: Asynchronous copy](/ptx/instruction-set/data-movement-and-conversion/asynchronous-copy)
- [9.7.9.26 Data Movement and Conversion Instructions: tensormap.replace](/ptx/instruction-set/data-movement-and-conversion/tensormap-replace)


---

← [Logic and Shift Instructions: shr](/ptx/instruction-set/logic-and-shift/shr) &nbsp; | &nbsp; [Cache Operators](/ptx/instruction-set/data-movement-and-conversion/cache-operators) →
