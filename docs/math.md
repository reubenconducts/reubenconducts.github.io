---
title: math
---

# {{ $frontmatter.title }}

i am a mathematician by training. my work generally falls under the umbrella of *homotopy theory*, the study of equivalences. this involves something called *algebraic K-theory* and *higher category theory*. both are outcroppings of math historically categorized as *algebraic topology*, though both have grown legs and walked far beyond that field.

## papers

### A universal characterization of noncommutative motives and secondary algebraic K-theory

with aaron mazel-gee. [arxiv:2104.04021](https://arxiv.org/abs/2104.04021)

**the setting.** algebraic K-theory has a well-known universal property, due to blumberg, gepner and tabuada: for small stable categories $\mathcal{A}$ and $\mathcal{B}$ with $\mathcal{A}$ compact, maps between their noncommutative motives compute K-theory,

$$
\hom_{\mathsf{Mot}}(\mathcal{L}(\mathcal{A}), \mathcal{L}(\mathcal{B})) \simeq \mathsf{K}(\mathrm{Fun}^{\mathrm{ex}}(\mathcal{A}, \mathcal{B})).
$$

taking $\mathcal{A}$ to be finite spectra recovers $\mathsf{K}(\mathcal{B})$ itself, and by Yoneda this determines the cyclotomic trace $\mathsf{K} \to \mathsf{TC}$.

*secondary* algebraic K-theory, introduced by toën and vezzosi, is a categorification of this story. where ordinary K-theory of a scheme $X$ is built from sheaves of vector spaces on $X$, secondary K-theory $\mathsf{K}^{(2)}(X)$ is built from sheaves of categories. it is meant to be an algebro-geometric analogue of elliptic cohomology, one step up in chromatic height from K-theory.

**what we prove.** we give the analogous universal property one categorical level up. to do this we introduce *stable 2-categories*: 2-categories whose hom-categories are stable, with biexact composition, and which admit finite coproducts and products that agree. quasicoherent sheaves of categories on a scheme form one.

::: theorem theorem a
for a small stable 2-category $\mathcal{X}$ and objects $A, B \in \mathcal{X}$, there is a canonical equivalence of spectra
$$
\hom_{\mathsf{Mot}(\mathcal{X})}(\mathcal{L}_{\mathcal{X}}(A), \mathcal{L}_{\mathcal{X}}(B)) \simeq \mathsf{K}(\hom_{\mathcal{X}}(A, B)).
$$
:::

::: theorem theorem b
for small stable 2-categories $\mathcal{X}$ and $\mathcal{Y}$ with $\mathcal{X}$ compact, there is a canonical equivalence of stable categories
$$
\hom_{\mathsf{Mot}_{2,1}}(\mathcal{L}_{2,1}(\mathcal{X}), \mathcal{L}_{2,1}(\mathcal{Y})) \simeq \mathsf{K}^{(2,1)}(\mathrm{Fun}^{\text{2-ex}}(\mathcal{X}, \mathcal{Y})).
$$
:::

combining the two gives the main result, a corepresentability theorem for secondary K-theory.

::: theorem theorem c
for compact stable 2-categories $\mathcal{X}$ and $\mathcal{Y}$, there is a canonical equivalence of spectra
$$
\hom_{\mathsf{Mot}_2}(\mathcal{L}_2(\mathcal{X}), \mathcal{L}_2(\mathcal{Y})) \simeq \mathsf{K}^{(2)}(\mathrm{Fun}^{\text{2-ex}}(\mathcal{X}, \mathcal{Y})).
$$
in particular, taking $\mathcal{X}$ to be the unit gives $\hom_{\mathsf{Mot}_2}(\mathcal{L}_2(\mathbf{1}), \mathcal{L}_2(\mathcal{Y})) \simeq \mathsf{K}^{(2)}(\mathcal{Y})$.
:::

just as the universal property of K-theory produces the cyclotomic trace, we expect theorem c to be the key input for constructing a *secondary* cyclotomic trace $\mathsf{K}^{(2)} \to \mathsf{TC}^{(2)}$, which would make secondary K-theory computable by trace methods.

**along the way.** the paper also develops the basics of *presentable enriched* $\infty$-categories. we show that presentable $\mathcal{V}$-categories are the same as $\mathcal{V}$-modules in presentable categories, and taking $\mathcal{V}$ to be $(n-1)$-categories gives a theory of presentable $(\infty, n)$-categories.

### Categorical Foundations for CuTe Layouts

with jack carlisle, jay shah and paul vankoughnett. [arxiv:2601.05972](https://arxiv.org/abs/2601.05972)

category theory applied to gpu programming: we give CUTLASS's CuTe layouts and their algebra a categorical foundation. there's a [restyled copy of our overview post](/writing/categorical-foundations-for-cute-layouts) on this site.
