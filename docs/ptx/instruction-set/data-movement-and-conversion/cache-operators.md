---
title: "Cache Operators"
outline: [2, 4]
---

# 9.7.9.1. Cache Operators {#cache-operators}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

PTX ISA version 2.0 introduced optional cache operators on load and store instructions. The cache
operators require a target architecture of `sm_20` or higher.

Cache operators on load or store instructions are treated as performance hints only. The use of a
cache operator on an `ld` or `st` instruction does not change the memory consistency behavior of
the program.

For `sm_20` and higher, the cache operators have the following definitions and behavior.



<div v-pre class="ptx-html-table"><table id="id683">
<caption>
<span>Table 30 </span><span>Cache Operators for Memory Load Instructions</span>
</caption>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Operator</p></th>
<th><p>Meaning</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>.ca</code></p></td>
<td>
<p>Cache at all levels, likely to be accessed again.</p>
<p>The default load instruction cache operation is ld.ca, which allocates cache lines in all
levels (L1 and L2) with normal eviction policy. Global data is coherent at the L2 level, but
multiple L1 caches are not coherent for global data. If one thread stores to global memory
via one L1 cache, and a second thread loads that address via a second L1 cache with <code>ld.ca</code>,
the second thread may get stale L1 cache data, rather than the data stored by the first thread.
The driver must invalidate global L1 cache lines between dependent grids of parallel threads.
Stores by the first grid program are then correctly fetched by the second grid program issuing
default <code>ld.ca</code> loads cached in L1.</p>
</td>
</tr>
<tr>
<td><p><code>.cg</code></p></td>
<td>
<p>Cache at global level (cache in L2 and below, not L1).</p>
<p>Use <code>ld.cg</code> to cache loads only globally, bypassing the L1 cache, and cache only in the L2
cache.</p>
</td>
</tr>
<tr>
<td><p><code>.cs</code></p></td>
<td>
<p>Cache streaming, likely to be accessed once.</p>
<p>The <code>ld.cs</code> load cached streaming operation allocates global lines with evict-first policy in
L1 and L2 to limit cache pollution by temporary streaming data that may be accessed once or
twice. When <code>ld.cs</code> is applied to a Local window address, it performs the <code>ld.lu</code>
operation.</p>
</td>
</tr>
<tr>
<td><p><code>.lu</code></p></td>
<td>
<p>Last use.</p>
<p>The compiler/programmer may use <code>ld.lu</code> when restoring spilled registers and popping function
stack frames to avoid needless write-backs of lines that will not be used again. The <code>ld.lu</code>
instruction performs a load cached streaming operation (<code>ld.cs</code>) on global addresses.</p>
</td>
</tr>
<tr>
<td><p><code>.cv</code></p></td>
<td>
<p>Don’t cache and fetch again (consider cached system memory lines stale, fetch again).</p>
<p>The ld.cv load operation applied to a global System Memory address invalidates (discards) a
matching L2 line and re-fetches the line on each new load.</p>
</td>
</tr>
</tbody>
</table></div>





<div v-pre class="ptx-html-table"><table id="id684">
<caption>
<span>Table 31 </span><span>Cache Operators for Memory Store Instructions</span>
</caption>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Operator</p></th>
<th><p>Meaning</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>.wb</code></p></td>
<td>
<p>Cache write-back all coherent levels.</p>
<p>The default store instruction cache operation is <code>st.wb</code>, which writes back cache lines of
coherent cache levels with normal eviction policy.</p>
<p>If one thread stores to global memory, bypassing its L1 cache, and a second thread in a
different SM later loads from that address via a different L1 cache with <code>ld.ca</code>, the second
thread may get a hit on stale L1 cache data, rather than get the data from L2 or memory stored
by the first thread.</p>
<p>The driver must invalidate global L1 cache lines between dependent grids of thread arrays.
Stores by the first grid program are then correctly missed in L1 and fetched by the second grid
program issuing default <code>ld.ca</code> loads.</p>
</td>
</tr>
<tr>
<td><p><code>.cg</code></p></td>
<td>
<p>Cache at global level (cache in L2 and below, not L1).</p>
<p>Use <code>st.cg</code> to cache global store data only globally, bypassing the L1 cache, and cache only
in the L2 cache.</p>
</td>
</tr>
<tr>
<td><p><code>.cs</code></p></td>
<td>
<p>Cache streaming, likely to be accessed once.</p>
<p>The <code>st.cs</code> store cached-streaming operation allocates cache lines with evict-first policy to
limit cache pollution by streaming output data.</p>
</td>
</tr>
<tr>
<td><p><code>.wt</code></p></td>
<td>
<p>Cache write-through (to system memory).</p>
<p>The <code>st.wt</code> store write-through operation applied to a global System Memory address writes
through the L2 cache.</p>
</td>
</tr>
</tbody>
</table></div>




---

← [Data Movement and Conversion Instructions](/ptx/instruction-set/data-movement-and-conversion/) &nbsp; | &nbsp; [Cache Eviction Priority Hints](/ptx/instruction-set/data-movement-and-conversion/cache-eviction-priority-hints) →
