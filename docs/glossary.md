---
title: SASS Instruction Glossary
description: Comprehensive reference for NVIDIA PTX and SASS assembly instructions
---

# SASS Instruction Glossary

A comprehensive reference guide for NVIDIA SASS instructions, organized by category as they appear in Nsight Compute. Each instruction is accompanied by sample usage and, where possible, related PTX.

::: info
This glossary is under construction.
:::

## Uniform Datapath

::: details `USEL`
:::

::: details `UIADD3`
:::

::: details `UVIRTCOUNT`
:::

::: details `USETMAXREG`
:::

## Integer

::: details `IMAD`
:::

## Control

::: details `@!P0 BRA`
:::

## Predicate

::: details `PLOP3`
:::

## Conversion

::: details `I2F`
:::

::: details `F2I`
:::

## Tensor Core Memory

::: details `UTCHMMA`
::: code-group
```python
cutlass.cute.nvgpu.tcgen05.MmaMXF4NVF4Op()
```
```ptx
blah blah blah
```
```sass
blah blah blah
```
:::

::: details `UTCBAR`
:::

## Tensor Memory Access

::: details `UTMALDG`
:::

## Load/Store

::: details `LDG`
:::

## Floating Point

::: details `FMNMX3`
:::

## Movement

::: details `SHFL.DOWN`
:::

::: details `SHFL.UP`
:::

## Miscellaneous

::: details `NOP`
:::

## Other

::: details `F2FP`
:::
