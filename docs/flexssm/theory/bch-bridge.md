---
title: The BCH Bridge
description: Baker–Campbell–Hausdorff as the bridge from "discretize a continuous LTV system" to "the cost of the generated transition monoid" — why the carry dimension is computable and why the scan combine is a cumulative sum.
---

# {{ $frontmatter.title }}

::: aside Advanced / research-level
This page connects the *generative* view of recurrences (Mamba-3 style: discretize a continuous system) to the *cost* view that powers the [Characterization Theorem](./characterization.md). It is research-level and uses Lie algebras, commutators, and Wedderburn theory. For the practical picture — the four generators and what "abelian" buys you — read [Admissibility](../concepts/admissibility.md) first.
:::

Two perspectives on a linear-attention / SSM layer meet here.

- **Discretization view (Mamba-3 style).** A layer is a *discrete approximation to a continuous linear time-varying system* $\dot h(t) = A(t)\,h(t) + B(t)\,x(t)$. The discrete transition you actually run is the image of a discretization map, $A_t = \exp(\Delta_t\,A(u_t))$. This is a **generative** theory: it tells you how to *manufacture* a transition ensemble with chosen expressivity.
- **Cost view (the [Characterization Theorem](./characterization.md)).** Given the discrete recurrence $S_t = A_t S_{t-1} + B_t$, the cost of a chunkwise algorithm is set by the **generated transition monoid** $\langle\{A_t\}\rangle$ — its dimension is the carry, its associative envelope decides whether the combine is GEMM-shaped. This is a **cost** theory: given the ensemble, what does it cost to evaluate chunkwise?

The seam between them is the question of where the cocycle values $\Phi(t,s)$ come from and what they cost to compose. **The Baker–Campbell–Hausdorff (BCH) formula is the bridge.** It carries the *additive* structure of the continuous generator to the *multiplicative* structure of the generated monoid — and it does so as a homomorphism **only on the commuting locus**. That one fact computes the carry dimension, explains why the cross-chunk combine is always a cumulative sum, and separates the [two efficient mechanisms](./characterization.md) on a single commutator.

## Setup and notation

The layer is the same affine input-dependent recurrence FlexSSM compiles, on a state $S_t\in\mathbb R^{d\times p}$:

$$S_t = A_t\,S_{t-1} + B_t,\qquad o_t = C_t\,S_t,\qquad A_t\in M_d(\mathbb R).$$

Unrolling gives $o = Mu$ with the **transition cocycle** $\Phi(t,s) = A_t A_{t-1}\cdots A_{s+1}$ in the off-diagonal blocks. A chunkwise algorithm composes a whole chunk into one boundary map $\Phi(C,0)=\prod_{t=1}^{C} A_t$ and scans those across chunks. The cost of that scan is the subject.

The discretization view supplies the transitions as exponentials of continuous generators:

$$A_t \;=\; \exp\!\big(\Delta_t\,A(u_t)\big),\qquad \Delta_t = \Delta(u_t)\in\mathbb R_{>0}.$$

Write $X_t := \Delta_t\,A(u_t)$ for the **log-transitions** (they live in the additive world of $M_d$), and let

$$\mathcal C \;:=\; \{\, s\,A(u) : s\ge 0,\ u\in\mathbb R^p \,\}\ \subseteq\ M_d(\mathbb R)$$

be the cone of continuous log-generators.

## 1. BCH and the exact dichotomy

Baker–Campbell–Hausdorff gives the logarithm of a product of two matrix exponentials as a series of nested commutators $[X,Y] := XY - YX$:

$$
\log\!\big(e^{X}e^{Y}\big)
\;=\; X + Y + \tfrac{1}{2}[X,Y]
\;+\; \tfrac{1}{12}\big([X,[X,Y]] + [Y,[Y,X]]\big)
\;-\; \tfrac{1}{24}\,[Y,[X,[X,Y]]] \;-\;\cdots
$$

**Every term past $X+Y$ is a nested commutator.** Composing a chunk is a product of exponentials, so by BCH

$$
\log\Phi(C,0) \;=\; \log\prod_{t=1}^{C}\exp(X_t)
\;=\; \underbrace{\sum_{t=1}^{C} X_t}_{\text{first order}} \;+\; \big(\text{nested brackets of the }X_t\big).
$$

This forces a sharp dichotomy.

- **Commuting generators** — $[A(u),A(u')] = 0$ for all inputs. Every bracket vanishes and **BCH terminates at first order**: $\log\Phi(C,0) = \sum_t X_t$. Composition of transitions *is* summation of log-transitions, so the cross-chunk combine collapses to a **cumulative sum**.
- **Non-commuting generators.** The bracket terms are nonzero, and longer products drive $\log\Phi$ out of the linear span of the $X_t$ into the entire **Lie algebra they generate under bracketing**. The combine becomes a full matrix multiply, and the carry fills up that Lie algebra.

The slogan "$\exp$ sends additive structure to multiplicative structure" is precisely this: for a commutative subalgebra $\mathfrak a$, the map $\exp:(\mathfrak a,+)\to(\exp\mathfrak a,\times)$ is a group isomorphism. The multiplicative monoid of transitions is, through $\log$, **literally the additive group of $\mathfrak a$**; composing chunk summaries is vector addition in $\mathfrak a$, and the carry is one element of $\mathfrak a$, of dimension $\dim\mathfrak a$. The homomorphism property holds **exactly on the commuting locus, and nowhere else.**

## 2. The carry-dimension lemma

This is what upgrades the scan invariant of the [Characterization Theorem](./characterization.md) from a quantity you *bound* to one you *compute from the generator*.

::: lemma Carry $=$ dimension of the generated Lie algebra
Let $\mathfrak g := \langle\mathcal C\rangle_{\mathrm{Lie}}$ be the Lie subalgebra of $M_d(\mathbb R)$ generated by the log-generator cone $\mathcal C$ (closure under linear combination and bracket). Then
$$\dim\,\overline{\langle\{A_t\}\rangle} \;=\; \dim\mathfrak g.$$
In particular, if $\mathcal C$ commutes then $\mathfrak g = \operatorname{span}\mathcal C$, the carry is $O\big(\dim\operatorname{span}\{A(u)\}\big)$, and the combine is a **cumulative sum** on $\mathfrak g$.
:::

**Proof sketch.** $\overline{\langle\{A_t\}\rangle}$ is the closure of the sub(semi)group generated by the one-parameter semigroups $\{\exp(sA(u)):s\ge 0\}$. By the standard Lie-theoretic correspondence — the algebraic version is the Borel stabilization argument (*Linear Algebraic Groups* §I.2) that the product sets stop growing in dimension at finite chunk length — the smallest algebraic subgroup whose Lie algebra contains $\mathcal C$ has Lie algebra precisely $\mathfrak g$, and the forward semigroup attains full dimension inside it once $\mathcal C$ Lie-generates. So $\dim\overline{\langle\{A_t\}\rangle} = \dim\mathfrak g$. The commuting case is the first-order BCH collapse of §1. $\square$

The reading: the cost theory cites Borel for the *existence* of a stable monoid dimension. **BCH tells you what it stabilizes to — $\dim\mathfrak g$ — and why the combine is a cumsum (first-order termination).**

::: aside Honest caveat (harmless for dimension)
The forward flows form a **semigroup**, not a group — $\exp(sA)^{-1} = \exp(-sA)$ leaves the cone $\mathcal C$. This does not affect the dimension count, which is all the carry needs. It *would* matter for a matching carry **lower** bound: there one needs the forward semigroup to have nonempty interior in the generated group, which holds when $\mathcal C$ Lie-generates and spans both signs of decay.
:::

## 3. A graded refinement: three regimes

Commuting-vs-not is the coarse split. BCH actually gives a **three-regime refinement** of the scan invariant, keyed on *how fast the bracket series terminates* — equivalently, on the lower central series of $\mathfrak g$.

| Regime | Bracket behavior | Combine | Carry | Zoo |
|---|---|---|---|---|
| **Abelian** $[\cdot,\cdot]=0$ | terminates at order $1$ | **cumsum** (linear) | $\dim\operatorname{span}\{A(u)\}$ | scalar $\mathbb S$, diagonal $\mathbb D$, rotation $\mathbb{R}\mathrm{ot}$ |
| **Nilpotent** $\mathfrak g$ nilpotent | terminates at finite order $c$ | **polynomial** (degree $c$), solve-free | $\dim\mathfrak g$ | unipotent $I + N$ |
| **Generic / semisimple** | never terminates | full matrix multiply | $\Theta(d^2)$ | dense |

This is the **infinitesimal shadow** of the monoid-dimension profile $C\mapsto\dim\mathcal N_C$. The profile grows as longer products excite higher brackets and stabilizes at $\dim\mathfrak g$ once $C$ exceeds the **generation length** of $\mathfrak g$:

- *abelian*: instantly, flat profile $\dim\mathcal N_C = \dim\mathfrak g$ for all $C\ge 1$;
- *nilpotent class $c$*: after $\sim c$ steps;
- *semisimple*: quickly, but to a $\Theta(d^2)$ value (the Householder / delta family filling up its generated Lie algebra by $C=\Theta(d)$).

The fact that "$\dim\mathcal N_C$ stops growing at finite $C$" attributed to Borel is, concretely, **the lower central series of $\mathfrak g$ terminating**.

### Why the scan axis and the solve axis are orthogonal

A flat generator list that keys on $\operatorname{rank}(A-I)$ would mis-route the **unipotent** family $A_t = I + N$ ($N$ strictly triangular) into the rank-$(d{-}1)$ low-rank **solve** branch. BCH supplies the correct key — the **bracket**:

- $N$ nilpotent $\Rightarrow$ $\exp(sN) = I + sN + \cdots + \tfrac{s^k}{k!}N^k$ **terminates** (polynomial in $s$, no transcendental);
- products of unipotents have a **terminating** BCH series (brackets of nilpotents eventually vanish), so the combine is a **polynomial scan with no solve**, whatever the perturbation rank.

So the scan axis (BCH termination order) and the solve axis (additive within-chunk perturbation rank) are **genuinely orthogonal**, and the unipotent family is the witness that separates them: high perturbation rank, but a polynomial, solve-free scan.

## 4. The design principle: fixed basis vs. moving basis

Here is the crisp generator-side form of the **Mechanism I / Mechanism II** split.

The practical commuting families — scalar, diagonal, rotation — share one structural property: **the transition is diagonal (or block-diagonal) in a fixed, input-independent basis.** Different tokens scale or rotate the *same* eigenvectors. "Simultaneously diagonalizable in a fixed basis" is exactly "pairwise commuting," so the family is abelian and lands in row 1 of §3: cumsum combine, $O(d)$ carry. Mamba-3's complex SSM uses a *fixed* channel pairing for its $2\times 2$ rotation blocks — input-independent — which is the entire reason the $R(\theta(u_t))$ commute across tokens and the carry stays $O(d)$.

The **delta rule** is the precise opposite. Its transition $I - \beta_t\,k_t k_t^{\top}$ has a special direction $k_t$ that is **data-dependent — the axis moves every token.** And

$$\big[\,k k^{\top},\ k' k'^{\top}\,\big] \;=\; (k^{\top}k')\,\big(k k'^{\top} - k' k^{\top}\big) \;\neq\; 0$$

generically (it vanishes only when $k \parallel k'$ or $k \perp k'$). A moving basis is a **non-commuting** family, so by the lemma its generated Lie algebra is $\Theta(d^2)$ and **Mechanism I (scan) is dead** — no small abelian carry, no cumsum. The WY / UT solve (Mechanism II) rescues it by abandoning the multiplicative / $\exp$ picture entirely and exploiting the *additive* within-chunk form $\prod_t (I - \beta_t k_t k_t^{\top}) = I - K\,T\,K^{\top}$ instead.

So the two efficient mechanisms have a one-line characterization on the commutator:

| | generator-side condition | priced by | lineage |
|---|---|---|---|
| **Mechanism I (scan)** | transitions in $\exp(\mathfrak g)$ for a **fixed-basis (commuting)** $\mathfrak g$ | BCH termination order (§3) | SSM / discretization — *Mamba-3 lives entirely here* |
| **Mechanism II (solve)** | **moving-basis** rank-$r$ updates; generated $\mathfrak g$ is full | within-window perturbation rank | associative memory / test-time regression — *delta, GDN, RWKV-7* |

This is **why** Mamba-3, being purely discretization-driven, has no delta term: $\exp$ of a fixed-basis decay generator can never produce a moving-axis reflection. The two lineages — "SSM viewpoint" vs. "associative memory" — are the two sides of the commutator.

::: aside Honest subtlety
A *single* small-$\beta$ Householder $I-\beta kk^\top$ (eigenvalues in $(0,1)$ and $1$) is symmetric positive, hence *is* pointwise an exponential — so the delta family is not literally outside $\exp$. The precise statement is that its **generated Lie algebra is full**, so Mechanism I yields no compression; the moving axis defeats the *scan*, not the existence of a logarithm.
:::

## 5. Where it lands: the cumsum is the first BCH term

The cumsum every scan kernel runs across chunk boundaries is not an implementation convenience — **it is the first BCH term**, and it is linear precisely because the brackets vanish.

| Generator | $\mathfrak g$ | carry | combine (this is the first BCH term) |
|---|---|---|---|
| Scalar $\mathbb S$ | $\mathbb R I$ | $1$ | cumsum of $\log a$ (the "log-cumsum") |
| Diagonal $\mathbb D$ | diagonal matrices, $\dim d$ | $d$ | per-channel cumsum of $\log a$ |
| Rotation $\mathbb{R}\mathrm{ot}$ | $\bigoplus_{d/2}\mathbb C$ (each block $aI + \theta J$) | $d$ | cumsum of $(\log r,\ \theta)$ — "magnitude + phase cumsum" |

For rotation, the angle cumsum carried across chunks is the kernel's `angle_state`; the carry machinery **is the abelian Lie algebra $\bigoplus_{d/2}\mathbb C$ written in coordinates** ($J = \left[\begin{smallmatrix}0 & -1\\ 1 & 0\end{smallmatrix}\right]$, $\operatorname{span}\{I, J\}\cong\mathbb C$).

### BCH unifies two invariants under one hypothesis

Commuting generators $\Rightarrow$ the generated *associative* envelope is commutative (if $[X,Y]=0$ then $XY = YX$) $\Rightarrow$ its semisimple part is $\bigoplus\mathbb R \oplus \bigoplus\mathbb C$, a product of fields with **all $n_i = 1$** (no $M_n$ for $n\ge 2$, since those are noncommutative; no $\mathbb H$) $\Rightarrow$ **not GEMM-shaped** (the combine sub-classification of the [Characterization Theorem](./characterization.md)). So a single hypothesis — *fixed basis / commuting family* — delivers **both**:

- the small carry of the scan invariant ($\dim\mathfrak g = O(d)$), and
- the cheap non-GEMM combine of the Wedderburn sub-classification (all simple factors $1\times 1$).

The GEMMs are thereby *forced inside the chunk* (the quadratic SSD attention form), which is exactly the realized kernel: cross-chunk combine = abelian cumsum, within-chunk work = dense score-tile GEMM.

::: aside The circulant cautionary tale
Algebraically a circulant family is the *same* kind of object — abelian $\bigoplus\mathbb C$ — but it is rendered intensity-poor only if one runs the FFT instead of chunked SSD. The Wedderburn profile bounds what the combine *can* be; the realized arithmetic intensity depends on which algorithm you pick for the abelian algebra.
:::

In one phrase: **Mamba-3's complex SSM is the maximal abelian generator family** — the largest fixed-basis $\mathfrak g$ one can write ($\bigoplus_{d/2}\mathbb C$, $\dim d$), squeezing all the expressivity commutativity permits before the carry would blow up. This is the cost-side image of the *expressivity-side* hierarchy: enlarging the generated monoid — negative eigenvalues, then rotation — is what climbs the $\mathsf{TC}^0 \to \mathsf{NC}^1$ state-tracking ladder, and Mamba-3 takes the rotation rung.

## Summary

- **BCH** = Baker–Campbell–Hausdorff; $\log(e^X e^Y) = X + Y + \tfrac12[X,Y] + \cdots$, all higher terms nested commutators.
- It is the **bridge** from the discretization view ($A_t = \exp(\Delta_t A(u_t))$) to the generated-monoid cost view: $\exp$ carries the additive generator structure to the multiplicative monoid, as a homomorphism **only when the generators commute**.
- **Lemma:** carry $= \dim\mathfrak g$, the Lie algebra generated by the log-generators. BCH computes the value Borel only guarantees stabilizes.
- **Three regimes** by bracket termination — abelian (cumsum) / nilpotent (polynomial) / generic (matmul) — refine the monoid-dimension profile via the lower central series, and show the scan axis $\perp$ solve axis.
- **Fixed basis $\Leftrightarrow$ commuting $\Leftrightarrow$ scan** (Mechanism I); **moving basis $\Leftrightarrow$ non-commuting $\Leftrightarrow$ solve** (Mechanism II). One commutator separates them.
- Commutativity pins **both** the small carry and the non-GEMM combine; the cross-chunk cumsum *is* the first BCH term, and Mamba-3's complex SSM is the maximal abelian generator.

## See also

- [The Characterization Theorem](./characterization.md) — the cost model the carry dimension feeds into, and the two-mechanism dichotomy this commutator analysis separates.
- [Admissibility](../concepts/admissibility.md) — the practical view of the four generators.
