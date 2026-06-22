---
title: "Issue Granularity"
outline: [2, 4]
---

# 9.7.16.5. Issue Granularity {#tcgen05-issue-granularity}

<div class="ptx-source-note"><em>Mirrored from <a href="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity" target="_blank" rel="noopener">NVIDIA's PTX ISA reference</a>.</em></div>

Each of the `tcgen05` operation has different requirements for the number of
threads/warps that needs to issue them.

The following table lists the execution granularity requirements of each of the
`tcgen05` operation:



<div v-pre class="ptx-html-table"><table id="tcgen05-ops-execution-granularity">
<caption>
<span>Table 46 </span><span>Execution granularity requirements for tcgen05 operations</span>
</caption>
<colgroup>
<col/>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>tcgen05 operation</p></th>
<th><p>.cta_group</p></th>
<th><p>Issue Granularity</p></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2">

<pre><code>.mma,
.cp,
.shift,
.commit
</code></pre>

</td>
<td><p>::1</p></td>
<td><p>An issue from a single thread in the current
CTA would initiate the base operation.</p></td>
</tr>
<tr>
<td><p>::2</p></td>
<td><p>Issue from a single thread from the
<a href="#tcgen05-cta-pair"><span>CTA-Pair</span></a> would initiate
the base operation.
When the current CTA issues the operation, the peer
CTA should be active and should not have exited.</p></td>
</tr>
<tr>
<td rowspan="2">

<pre><code>.alloc,
.dealloc,
.relinquish_alloc_permit
</code></pre>

</td>
<td><p>::1</p></td>
<td><p>Issue from a single warp in the current CTA
would initiate the allocation management instruction.</p></td>
</tr>
<tr>
<td><p>::2</p></td>
<td><p>Issue from two warps, one in each of the current CTA
and its <a href="#tcgen05-peer-cta"><span>Peer CTA</span></a>, in order to
collectively perform the operation, i.e., the first
warp to perform the operation could block until the
the second warp in the <a href="#tcgen05-peer-cta"><span>Peer CTA</span></a>
also performs the operation (see examples below).</p></td>
</tr>
<tr>
<td>

<pre><code>.ld,
.st,
.wait::{ld, st}
</code></pre>

</td>
<td><p>N/A</p></td>
<td><p>Issue from a warp in the current CTA can access only
1/4 of the Tensor Memory of the current CTA. So, a
warpgroup is needed to access the entire Tensor Memory
of the current CTA.</p></td>
</tr>
<tr>
<td>

<pre><code>.fence::*
</code></pre>

</td>
<td><p>N/A</p></td>
<td><p>A thread needs to fence all its accesses to the tensor
memory that it wants to order with other accesses to
the tensor memory from other threads.</p></td>
</tr>
</tbody>
</table></div>



The following example shows that:

- Before attempting to deallocate Tensor Memory, it suffices to ensure that there are no concurrent
  Tensor Memory accesses from the [Peer CTA](#tcgen05-peer-cta).

- Warps can immediately exit after deallocating Tensor Memory; no extra synchronization required.



<div v-pre class="ptx-html-table"><table id="tcgen05-example-deallocate-before-exit">
<caption>
<span>Table 47 </span><span>Example of deallocating Tensor Memory before CTA exit.</span>
</caption>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>CTA0 Warp</p></th>
<th><p>CTA1 Warp</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>barrier.cluster.arrive;
barrier.cluster.wait;
tcgen05.dealloc.2cta.sync.aligned;
exit;</p></td>
<td><p>barrier.cluster.arrive;
barrier.cluster.wait;
tcgen05.dealloc.2cta.sync.aligned;
exit;</p></td>
</tr>
</tbody>
</table></div>



This example uses a cluster barrier for illustration purposes but in practice other
synchronization mechanisms are often used.

The following example illustrates a scenario in which the program exhibits non-deterministic
behavior due to incorrect synchronizaton because `.dealloc` may or may not block:



<div v-pre class="ptx-html-table"><table id="tcgen05-example-non-deterministic-deallocation-hang">
<caption>
<span>Table 48 </span><span>Example of non-determinstic hang due to incorrect synchronization</span>
</caption>
<colgroup>
<col/>
<col/>
</colgroup>
<thead>
<tr>
<th><p>CTA0 Warp</p></th>
<th><p>CTA1 Warp</p></th>
</tr>
</thead>
<tbody>
<tr>
<td><p>barrier.cluster.arrive;
barrier.cluster.wait;
tcgen05.dealloc.2cta.sync.aligned;
exit;</p></td>
<td><p>tcgen05.dealloc.2cta.sync.aligned;
barrier.cluster.arrive;
barrier.cluster.wait;
exit;</p></td>
</tr>
</tbody>
</table></div>



## 9.7.16.5.1. CTA Pair {#tcgen05-cta-pair}

Any 2 CTAs within the cluster whose `%cluster_ctarank` differs by the last bit only
is said to form a CTA pair.

Within a CTA pair, the CTA whose last bit in the `%cluster_ctarank` is:

- 0 is termed the even numbered CTA within the CTA pair.

- 1 is termed as the odd numbered CTA within the CTA pair.

Most of the `tcgen05` operations can either execute at a single CTA level granularity OR
at a CTA pair level granularity. When a `tcgen05` operation is performed at CTA pair
granularity, the Tensor Memory of both the CTAs within the CTA pair are accessed. The set
of threads that need to issue the `tcgen05` operation is listed in the
[Issue Granularity](#tcgen05-issue-granularity).

## 9.7.16.5.2. Peer CTA {#tcgen05-peer-cta}

The peer CTA of the odd CTA within the CTA pair is the even CTA in the same pair.
Similarly, the peer CTA of the even CTA within the CTA pair is the odd CTA in the same pair.


---

← [Matrix Descriptors](/ptx/instruction-set/tensorcore-5th-generation/matrix-descriptors) &nbsp; | &nbsp; [Memory Consistency Model for 5th generation of TensorCore operations](/ptx/instruction-set/tensorcore-5th-generation/memory-consistency-model-for-5th-generation-of-tensorcore-operations) →
