---
title: The Characterization Theorem
description: The provable shell of the admissibility conjecture — a frozen cost model, two mechanisms (scan and solve), sufficiency proven unconditionally, necessity proven outside a quarantined exceptional class, and the one open ingredient.
---

# {{ $frontmatter.title }}

::: aside Advanced / research-level
This page is the provable core of the theory behind FlexSSM's [admissibility](../concepts/admissibility.md) check. It is research-level and assumes comfort with algebraic groups, Lie algebras, and bilinear complexity. If you just want to *use* FlexSSM, read [Admissibility](../concepts/admissibility.md) instead — it gives the practical version (affine-in-state, the four generators) without the proofs.
:::

When [Admissibility](../concepts/admissibility.md) says a recurrence "has an efficient chunkwise form," it is leaning on a precise theorem. That theorem freezes a cost model, characterizes which input-dependent linear recurrences are GPU-efficient through **two mechanisms** — a *scan* and a *solve* — proves the easy direction (sufficiency) unconditionally, proves the hard direction (necessity) **everywhere except a precisely defined exceptional class** $\mathcal E$, and shows that $\mathcal E$ is *exactly* the locus where the question is open today. The scan invariant is the generated-monoid dimension, computed via the [BCH bridge](./bch-bridge.md); the solve invariant is the within-window perturbation rank.

This is the honest version. Sufficiency is proven and runs in `flexssm/`. Necessity is proven outside $\mathcal E$, conditional on one isolated bilinear-complexity ingredient and the standing hypothesis $\omega>2$. We keep that distinction visible throughout.

::: aside Standing conventions
All asymptotics are in the state dimension $d\to\infty$. An *ensemble* fixes, uniformly in $d$: a degree bound $\delta$, an input width $p=p(d)$ with $p=o(d)$ (so the state $S\in\mathbb R^{d\times p}$ has $dp=o(d^2)$ entries), a length $L=\operatorname{poly}(d)$, and a chunk length $C$ with $d\le C\le\operatorname{poly}(d)$. Two hardware parameters — fast-memory size $M$ and matmul-oracle threshold $k_0$ — are fixed **before** any quantification over ensembles. We also fix, as a **standing structural hypothesis**, that the matrix-multiplication exponent satisfies $\omega>2$: generic $d\times d$ products cost $\Theta(d^\omega)=\omega(d^2)$. This is a genuine premise, not a convenience — the whole dichotomy collapses at $\omega=2$ (see [E.5](#e-5-the-dichotomy-is-a-super-quadratic-matmul-phenomenon) below).
:::

## Part A — The object and the cost model (frozen)

**A.1 — Transition ensemble.** An ensemble is a sequence of polynomial maps $A^{(d)}:\mathbb R^{p}\to M_d(\mathbb R)$ of total degree $\le\delta$, with image $\mathcal A_d:=\operatorname{im}A^{(d)}$. On an input $u=(u_1,\dots,u_L)$ it drives the same [affine-in-state recurrence](../concepts/recurrence-model.md) FlexSSM compiles:

$$
S_t=A_t\,S_{t-1}+B_t,\qquad o_t=C_t\,S_t,\qquad A_t:=A^{(d)}(u_t)\in M_d(\mathbb R).
$$

Unrolled, $o=Mu$ with $M_{t,s}=C_t\,\Phi(t,s)\,B_s$ and **cocycle** $\Phi(t,s)=A_t\cdots A_{s+1}$.

**A.2 — Chunked scheme.** A *chunked scheme* cuts the sequence into $L/C$ chunks and consists of: a per-chunk local summary (each chunk reads only its own inputs); a fixed inter-chunk communication pattern of depth $R$ rounds, each transporting messages of width $\le m$; and a per-chunk local finish producing outputs from its own inputs and the messages it received. Its **cost vector** is $(R,m,W,\mathrm{IO})$:

- **round depth** $R\le L/C$ — sequential chunk-passing is *permitted*;
- **carry width** $m$ — max message width;
- **work** $W$ — total arithmetic operations;
- **I/O** $\mathrm{IO}$ — transfers in the two-level memory model of size $M$.

The scheme is *correct* if it outputs $o=Mu$ for every input.

::: definition Matmul-richness
A scheme is **matmul-rich** if a $1-o(1)$ fraction of its operations occur inside dense matrix-multiply oracle calls on operands of dimension $\ge k_0$ — equivalently, its arithmetic intensity matches the matmul regime, $\mathrm{IO}=O(W/\sqrt M)$. In particular a *sequential* scheme's per-step state update must itself be such a GEMM, not a use-once matrix–vector product.
:::

::: definition The efficiency predicate $(\dagger)$
Ensemble $\mathcal A$ is **GPU-efficient** if there exists a correct chunked-scheme family with
$$
(\dagger)\qquad
\underbrace{R\le L/C}_{\text{seq. allowed}},\quad
\underbrace{m=o(d^2)}_{\text{small carry}},\quad
\underbrace{W=\widetilde O(L\,d^{2})}_{\text{near-state-quadratic}},\quad
\underbrace{\text{matmul-rich}}_{\text{for every fixed }k_0}.
$$
:::

The three teeth do distinct jobs. The carry bound $m=o(d^2)$ forbids transporting a generic dense $d\times d$ operator between chunks. The work bound $\widetilde O(Ld^2)$ forbids the "compute every cumulative product as a $d^\omega$ GEMM" escape — **this is exactly where the standing $\omega>2$ enters**, since at $\omega=2$ that escape is itself on-budget. Matmul-richness forbids the sequential dense RNN (a use-once matvec per token). **All three are needed**: drop any one and generic dense re-enters, since *every* recurrence has *some* chunked form. Existence is universal; the dichotomy lives only in the joint cost vector.

## Part B — The two invariants and the two mechanisms

### Mechanism I — the scan (transition-monoid dimension)

::: definition Scan invariant
Let $\langle\mathcal A_d\rangle\subseteq M_d$ be the multiplicative monoid generated by $\mathcal A_d$, and
$$
\mu(\mathcal A):=\dim\overline{\langle\mathcal A_d\rangle}^{\,\mathrm{Zar}}\in\{0,1,\dots,d^2\}
$$
its Zariski-closure dimension (well-defined and semialgebraic by Tarski–Seidenberg). Call $\mathcal A$ **scan-favorable** when $\mu(\mathcal A)=o(d^2)$.
:::

This is the **carry dimension**: how much information must cross a chunk boundary. The [BCH bridge](./bch-bridge.md) makes it computable — for a discretization-derived ensemble $\mathcal A_d=\{\exp(s\,A(u)):s\ge0,\,u\}$, the carry-dimension lemma gives $\mu(\mathcal A)=\dim\mathfrak g$, where $\mathfrak g=\langle\{A(u)\}\rangle_{\mathrm{Lie}}$ is the Lie algebra generated by the continuous generators.

::: aside Sub-classification (not a gate)
Via the Wedderburn data of the associative envelope $\mathfrak A_d=\operatorname{span}\langle\mathcal A_d\rangle\cong\bigoplus_i M_{n_i}(D_i)\oplus\operatorname{rad}$, the inter-chunk *combine* is additionally GEMM-shaped iff $\max_i n_i\to\infty$. This refines the combine but is **not** a gate for $(\dagger)$ — diagonal and rotation enter through the scan directly, with a cheap (non-GEMM) cumsum combine.
:::

### Mechanism II — the solve (bounded perturbation rank)

::: definition Solve invariant
$\mathcal A$ has **perturbation rank $r$ over a scan base** if every transition factors as
$$
A(u)=G(u)\,\bigl(I+N(u)\bigr),\qquad G(u)\in\exp(\mathfrak g)\text{ with }\dim\mathfrak g=o(d^2),\quad \operatorname{rank}N(u)\le r=O(1).
$$
:::

Pure delta is $G=I$; gated / DPLR families take $G$ scalar or diagonal. The factorization is what lets the two mechanisms *compose*.

### Apply cost and the covered class

::: definition Apply cost
$\operatorname{ac}(\mathcal A)$ is the minimal arithmetic to evaluate the matrix–vector product $A(u)\,v$ for $v\in\mathbb R^d$, uniformly over $u$. Dense $=\Theta(d^2)$; butterfly / sparse-factor $=O(d\log d)$; diagonal $=\Theta(d)$.
:::

::: definition The covered class
$$
\mathcal C_{\mathrm{cov}}:=\bigl\{\mathcal A:\ \mu(\mathcal A)=o(d^2)\bigr\}\ \cup\ \bigl\{\mathcal A:\ \mathcal A\text{ has bounded perturbation rank over a scan base}\bigr\}.
$$
The first set is **Mechanism I** (scan); the second is **Mechanism II** (solve); the factorization above closes them under composition.
:::

::: definition The exceptional class $\mathcal E$
$$
\mathcal E:=\Bigl\{\mathcal A:\ \underbrace{\mu(\mathcal A)=\Omega(d^2)}_{\text{no scan}}\ \wedge\ \underbrace{\mathcal A\text{ has no bounded perturbation rank}}_{\text{no solve}}\ \wedge\ \underbrace{\operatorname{ac}(\mathcal A)=o(d^2)}_{\text{sub-quadratic to apply}}\Bigr\}.
$$
:::

$\mathcal E$ is the **structured-dense** corner: the generated monoid is full (no small-carry scan exists), there is no low-rank within-window structure (the solve route is unavailable), yet the transition is cheaper than dense to apply (so it is not excludable as "honestly dense"). The canonical inhabitant is **butterfly / sparse-factor** transitions $A(u)=\prod_{i=1}^{\log d}F_i(u)$ with fixed-sparsity factors: $\operatorname{ac}=O(d\log d)$, generated monoid plausibly all of $GL_d$, no bounded perturbation rank.

## Part C — The theorem

::: theorem Two-mechanism characterization of GPU-efficiency, modulo $\mathcal E$
Fix the cost model $(\dagger)$ of A.4. For every transition ensemble $\mathcal A$:

**(i) Sufficiency — unconditional.** If $\mathcal A\in\mathcal C_{\mathrm{cov}}$ then $\mathcal A$ is GPU-efficient. Concretely:

- *Scan.* If $\mu(\mathcal A)=o(d^2)$, the monoid scan in $\mu$-dimensional group coordinates (carry $\mu+O(dp)=o(d^2)$, round depth $O(\log(L/C))$), with on-demand $d\times d$ materialization of $\Phi(t,0)$ feeding the prescaled within-chunk semiseparable GEMM, realizes $(\dagger)$.
- *Solve.* If $\mathcal A$ has perturbation rank $r$ over a scan base, the sequential-chunk scheme (carry $O(dp)=o(d^2)$, round depth $L/C$) with the compact-WY triangular solve $\prod(I+N_t)=I-K\,T\,K^{\top}$ converting the within-chunk tangle into GEMMs of inner dimension $C$, realizes $(\dagger)$.
- *Composition.* The two compose along the factorization $A=G(I+N)$.

**(ii) Necessity — for every $\mathcal A\notin\mathcal E$.** If $\mathcal A\notin\mathcal E$ and $\mathcal A$ is GPU-efficient, then $\mathcal A\in\mathcal C_{\mathrm{cov}}$. Equivalently, **outside $\mathcal E$,**
$$
\mathcal A\text{ is GPU-efficient}\ \Longleftrightarrow\ \mu(\mathcal A)=o(d^2)\ \text{ or }\ \mathcal A\text{ has bounded perturbation rank over a scan base.}
$$

**(iii) The exceptional class is exactly the open locus.** For $\mathcal A\in\mathcal E$ the predicate $(\dagger)$ is **undetermined** by present technology: $\mathcal E$ contains no ensemble proven GPU-efficient and none proven GPU-inefficient. Resolving any $\mathcal A\in\mathcal E$ requires either (a) a *new* matmul-rich mechanism distinct from scan and solve, or (b) a lower bound showing no matmul-rich $\widetilde O(Ld^2)$ scheme exists for a sub-quadratic-apply, full-monoid, non-low-rank family.
:::

## Part D — What is proven, and the one open ingredient

### (i) Sufficiency is fully proven

Both constructions are explicit and validated in `flexssm/`.

- **Scan.** The carry is an element of $\overline{\langle\mathcal A_d\rangle}$, an algebraic monoid of dimension $\mu$ with **polynomial** multiplication; composing summaries is that polynomial law, so the scan is $\widetilde O(L)$ in the $\mu$ coordinates with $O(\log)$ depth. The $d\times d$ matrix $\Phi(t,0)=\exp(\log\text{-carry})$ is materialized **only at the point of use** (operand prescale), $O(d^2)$ per token as a GEMM, never carried. The within-chunk block is the rank-$d$ semiseparable form $\widetilde C_t\widetilde B_s^{\top}$ — a GEMM. Hence $m=o(d^2)$, $W=\widetilde O(Ld^2)$, matmul-rich. The abelian case (BCH first-order — see [the BCH bridge](./bch-bridge.md)) degenerates the group-coordinate scan to a **cumsum** and the prescale to $O(d)$ elementwise; the kernel realizes exactly this.
- **Solve.** Compact-WY (Bischof–Van Loan; Schreiber–Van Loan), one $O(C^2r)$ triangular solve per chunk, after which all chunk work is GEMMs of inner dimension $C\ge k_0$. The cross-chunk carry is the state itself, $O(dp)$, passed sequentially.

### (ii) Necessity rests on a single quarantining lemma

Partition the non-covered ensembles. $\mathcal A\notin\mathcal C_{\mathrm{cov}}$ means $\mu(\mathcal A)=\Omega(d^2)$ **and** no bounded perturbation rank. Split on apply cost:

- If $\operatorname{ac}(\mathcal A)=o(d^2)$: that is exactly $\mathcal E$ — excluded by hypothesis in (ii).
- If $\operatorname{ac}(\mathcal A)=\Omega(d^2)$: this is the **honestly-dense** locus, handled by the lemma below.

These two halves are handled separately. The **few-round half is unconditional**; the **sequential half** is the only piece that was ever open, and it reduces to one isolated bilinear-complexity statement.

::: proposition Few-round half (unconditional)
Any scheme with $R=O(1)$ rounds has carry $m\ge\dim\mathcal N_C=\mu(\mathcal A)=\Omega(d^2)$ — violating $m=o(d^2)$. This needs no hypothesis beyond $\mu(\mathcal A)=\Omega(d^2)$; it is the geometric carry bound, with $\dim\mathcal N_C$ stabilized to $\mu=\dim\mathfrak g$ via the [BCH bridge](./bch-bridge.md).
:::

The remaining schemes have $R=\omega(1)$ rounds *and* small carry — they trade round-depth for carry, escaping the carry bound. These are killed by the sequential lemma.

::: lemma Sequential honestly-dense hardness
Suppose $\mathcal A$ satisfies:

- **(H1) Full monoid.** $\mu(\mathcal A)=\dim\overline{\langle\mathcal A_d\rangle}=\Omega(d^2)$.
- **(H2) Multiplicative general position.** For each chunk, the cocycle map $\Gamma_c:(u_t)_{t\in c}\mapsto(\Phi(t,0_c))_{t\in c}$ has generic image dimension $\Theta(Cd^2)$ — the $C$ within-chunk prefix products are algebraically independent, with no nontrivial shared factorization.
- **(H3) No fast apply.** $\operatorname{ac}(\mathcal A)=\Omega(d^2)$, no displacement / butterfly structure.
- **(H4) Narrow head.** $p=o(\sqrt M)$.
- **(H5) Super-quadratic matmul.** $\omega>2$ (the standing hypothesis).

Assume the **cocycle-necessity (CN)** ingredient below. Then no correct chunked scheme for $\mathcal A$ with carry $m=o(d^2)$ achieves both $W=\widetilde O(Ld^2)$ and matmul-richness.
:::

::: aside (CN) — the one open ingredient
For a general-position family (H1–H2), any correct scheme evaluating $o_t=\sum_{s\le t}C_t\,\Phi(t,s)\,B_s\,u_s$ in which every transition-consuming operation has *inner width $\ge\sqrt M$* must explicitly form $\Omega(L)$ of the cocycles $\Phi(\cdot,\cdot)$ as dense $d\times d$ matrices. Equivalently: this bilinear form has no matmul-rich algorithm of work $o(Ld^\omega)$ for general-position $A_\bullet$. **Not claimed as proven.**
:::

**Proof sketch of the lemma.** Classify every operation consuming a transition entry by the **inner width** $w$ of the multiply it sits in.

- *Step 0 — the $\sqrt M$ threshold is the matmul-rich threshold.* A multiply of $A_t$ ($d\times d$) against a $d\times w$ operand does $\Theta(d^2 w)$ flops on $\Theta(d^2+dw)$ reads, intensity $\Theta(\min(w,d))$. Matmul-richness requires intensity $\Theta(\sqrt M)$ on a $1-o(1)$ fraction of work, so an operation is matmul-rich **iff** $w\ge\sqrt M$. Call $w<\sqrt M$ *matvec-mode*, $w\ge\sqrt M$ *product-mode*. *(Definitional.)*
- *Step 1 — matvec-mode cannot carry richness.* Matvec-mode ops have intensity $o(\sqrt M)$. The naïve realizations all live here: the state recurrence $S_t=A_tS_{t-1}+B_t$ applies $A_t$ to the $d\times p$ state, inner width $p=o(\sqrt M)$ by (H4). So if a $1-o(1)$ fraction of transition-work is matvec-mode, the scheme is not matmul-rich. *(Solid.)*
- *Step 2 — product-mode busts the work budget.* By Steps 0–1 a $1-o(1)$ fraction of transition-work must be product-mode. By **(CN)** these wide multiplies must build $\Omega(L)$ cocycles; by **(H2)** no amortization collapses them, forcing $\Omega(C)$ genuine dense products per chunk, $\Omega(L)$ total; by **(H3)** each is a generic $d\times d\times d$ product, $\Theta(d^\omega)$. So product-mode work is $\Omega(Ld^\omega)$, which by **(H5)** is $\omega(\widetilde O(Ld^2))$ — over budget. *(Solid given CN.)*
- *Step 3 — exhaustive.* Every transition-consuming op is matvec- or product-mode (Step 0); richness forbids the first carrying the work (Step 1) and the second busts the budget (Step 2). $\blacksquare$ *(modulo CN)*

::: aside Status of the lemma
Steps 0, 1, 3 and the *accounting* in Step 2 are unconditional; the **only** gap is **(CN)** — that matmul-richness forces materializing the cocycles. This is an upper-bound-free statement about the bilinear map $(A_\bullet,B_\bullet,C_\bullet,u)\mapsto o$, stronger than tensor-rank lower bounds (which bound multiplications, not "largest matmul sub-tensor"). Not claimed as proven.
:::

**CN is calibrated exactly to the $\mathcal E$ boundary.** CN is plausible *here* because (H2)+(H3) leave no structure for a clever scheme to exploit — the only matmul-rich route is to build the products. $\mathcal E$ is defined by dropping (H3): a butterfly family has $\operatorname{ac}=O(d\log d)$, so its sparse-factor structure may furnish a matmul-rich third route bypassing dense product-formation — i.e. CN may *fail* on $\mathcal E$. So the open status of $\mathcal E$ in Part C(iii) and the conjectural status of CN are the **same gap viewed twice**.

### (iii) Openness is by construction

$\mathcal E$ is defined as the locus where the lemma's proof breaks (its $\operatorname{ac}=\Omega(d^2)$ hypothesis fails) **and** both constructive mechanisms are inapplicable ($\mu$ full, no bounded rank). Neither horn of the disjunction in (iii) is currently decidable.

## Part E — Remarks

### E.1 — The whole zoo is covered, and lands in (i)

Scalar / RetNet, diagonal / GLA / Mamba-2, rotational / Mamba-3 are scan with $\mu=O(d)$ (Mechanism I, abelian — combine is a cumsum). Multi-head block-diagonal with head size $g$ is scan with $\mu=\Theta(dg)$, GEMM-shaped when $g\to\infty$. DeltaNet / GDN / KDA / RWKV-7 / DeltaProduct are solve, $r=O(1)$ (Mechanism II). Mamba-3 is a *composition* (scalar-or-rotational $G$, no $N$); MesaNet / TTT-linear sit in the solve slot via the ridge / gradient-step within-chunk solver. **None is in $\mathcal E$** — which is exactly why FlexSSM's [admissibility check](../concepts/admissibility.md) accepts all of them.

### E.2 — Why $(\dagger)$ allows $R\le L/C$

The two mechanisms are *not* distinguished by their invariant alone but by their **parallel shape**, and $(\dagger)$ must admit both: scan spends $\mu=o(d^2)$ carry to *buy* log-depth; solve spends $L/C$ sequential depth to *save* the $\Theta(d^2)$ carry it would otherwise need (delta's monoid is full, so a few-round delta scheme provably costs $\Theta(d^2)$ carry by the few-round bound — it is genuinely a sequential phenomenon). Requiring $R=O(1)$ is correct for the *lower bound* but wrongly excludes Mechanism II from the *predicate*; $(\dagger)$ repairs this by separating the round budget of the predicate from the $R=O(1)$ regime of the bound.

### E.3 — Relation to the admissibility conjecture

This theorem is the **provable shell** of the full conjecture. The conjecture asserts necessity *everywhere*; the theorem proves necessity *everywhere except $\mathcal E$*, and identifies $\mathcal E$ — not "all hard families," but precisely the full-monoid, no-low-rank, sub-quadratic-apply families — as the entire residue. The counterexample candidates (butterfly / sparse-factor; large-radical non-semisimple envelopes whose radical might admit a non-WY solve) are exactly the inhabitants of $\mathcal E$. The conjecture is then the sharp statement **"$\mathcal E$ contributes nothing new": every $\mathcal A\in\mathcal E$ is GPU-inefficient** — equivalently, scan and solve are the only two matmul-rich mechanisms. Proving that *is* proving the conjecture; finding one efficient $\mathcal A\in\mathcal E$ refutes it and names the third mechanism.

### E.4 — Two refinements

(a) The scan gate is $\mu=o(d^2)$ alone; GEMM-shapedness of the *combine* is a sub-classification, not a requirement — so diagonal / rotation enter (i) directly, not through a degenerate $r=0$ backdoor of the solve clause. (b) The two GEMM sources are named separately: the *within-chunk semiseparable form* (present whenever carry is small) and the *inter-chunk combine* (GEMM-shaped only when the Wedderburn blocks grow).

### E.5 — The dichotomy is a super-quadratic-matmul phenomenon {#e-5-the-dichotomy-is-a-super-quadratic-matmul-phenomenon}

The standing hypothesis $\omega>2$ is not cosmetic. If $\omega=2$, the cocycle-scan route (Step 2 of the lemma) costs only $\widetilde O(Ld^2)$ — on-budget — and is matmul-rich, so honestly-dense itself would satisfy $(\dagger)$ and the **entire scan/solve taxonomy would collapse**: dense would be no costlier than structured. The reason structured families beat dense is *exactly* that forming products of generic matrices is super-quadratic. The characterization is thus correctly conditional on $\omega>2$, and that conditionality locates the whole phenomenon in the cost of generic matrix multiplication.

## The one load-bearing open step

Everything in Part (i) is constructive; the few-round half of Part (ii) is proven. The **single** load-bearing gap is the **cocycle-necessity (CN)** ingredient of the sequential honestly-dense lemma — that matmul-richness forces materializing $\Omega(L)$ cocycles for a general-position transition family. Granting CN (and the standing $\omega>2$), Part (ii) closes and $\mathcal E$ stands as the sole open locus, at which point the entire program reduces to the two named questions of Part C(iii) on $\mathcal E$ — which, by the calibration note above, are themselves the same CN gap viewed from the structured side.

## See also

- [Admissibility](../concepts/admissibility.md) — the practical, proof-free version this theorem underwrites.
- [The BCH Bridge](./bch-bridge.md) — how the scan invariant $\mu$ becomes computable from the generator, and why the scan combine is a cumsum.
