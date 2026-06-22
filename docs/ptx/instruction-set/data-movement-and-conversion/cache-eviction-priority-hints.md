---
title: "Cache Eviction Priority Hints"
outline: [2, 4]
---

# 9.7.9.2. Cache Eviction Priority Hints {#cache-eviction-priority-hints}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-eviction-priority-hints" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

PTX ISA version 7.4 adds optional cache eviction priority hints on load and store
instructions. Cache eviction priority requires target architecture `sm_70` or higher.

Cache eviction priority on load or store instructions is treated as a performance hint. It is
supported for `.global` state space and generic addresses where the address points to `.global`
state space.



<div v-pre class="ptx-html-table"><table id="id685">
<caption>
<span>Table 32 </span><span>Cache Eviction Priority Hints for Memory Load and Store Instructions</span>
</caption>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>Cache Eviction Priority</p></th>
<th><p>Meaning</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p><code>evict_normal</code></p></td>
<td><p>Cache data with normal eviction priority. This is the default eviction priority.</p></td>
</tr>
<tr>
<td><p><code>evict_first</code></p></td>
<td><p>Data cached with this priority will be first in the eviction priority order and
will likely be evicted when cache eviction is required. This priority is suitable
for streaming data.</p></td>
</tr>
<tr>
<td><p><code>evict_last</code></p></td>
<td><p>Data cached with this priority will be last in the eviction priority order and will
likely be evicted only after other data with <code>evict_normal</code> or <code>evict_first</code>
eviction priotity is already evicted. This priority is suitable for data that
should remain persistent in cache.</p></td>
</tr>
<tr>
<td><p><code>evict_unchanged</code></p></td>
<td><p>Do not change eviction priority order as part of this operation.</p></td>
</tr>
<tr>
<td><p><code>no_allocate</code></p></td>
<td><p>Do not allocate data to cache. This priority is suitable for streaming data.</p></td>
</tr>
</tbody>
</table></div>




---

← [Cache Operators](/ptx/instruction-set/data-movement-and-conversion/cache-operators) &nbsp; | &nbsp; [Data Movement and Conversion Instructions: mov](/ptx/instruction-set/data-movement-and-conversion/mov) →
