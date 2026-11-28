<template>
  <div class="home">
    <section class="intro">
      <div>
        <h1 class="name">reuben stern</h1>
        <p class="role">
          research scientist at
          <a href="https://www.colfax-intl.com" target="_blank" rel="noopener">colfax international</a>,
          working on kernel engineering and general accelerated computing research.
        </p>
        <div class="actions">
          <a class="btn primary" href="mailto:reuben-stern@colfax-intl.com">email me</a>
          <a class="btn" href="https://github.com/reubenconducts" target="_blank" rel="noopener">github</a>
        </div>
      </div>

      <!-- Redrawn from the composition example in "Categorical Foundations for CuTe Layouts"
           (generated; arrows use the #hero-tail/#hero-head markers, styling is in the CSS below). -->
      <figure class="hero-figure">
        <svg class="diagram" viewBox="0 -20 540 640" role="img" aria-label="Tuple morphism diagrams: f prime and g prime chained together, and below them their composite g prime after f prime.">
          <defs>
          <marker id="hero-tail" viewBox="-1 -9 2 18" markerWidth="2" markerHeight="18" markerUnits="userSpaceOnUse" orient="auto">
          <path d="M0-8V8"/>
          </marker>
          <marker id="hero-head" viewBox="-14 -8 16 16" markerWidth="16" markerHeight="16" markerUnits="userSpaceOnUse" orient="auto">
          <path d="M-12-6.5L0 0-12 6.5"/>
          </marker>
          </defs>
          <text x="20" y="239">6</text>
          <text x="20" y="175">6</text>
          <text x="170" y="239">2</text>
          <text x="170" y="175">3</text>
          <text x="170" y="111">6</text>
          <path class="ref" d="M40.5 230L94.9 207.6M94.9 207.6L149.5 166M94.9 207.6L149.5 230"/>
          <path class="ref" d="M40.5 166L149.5 102"/>
          <text x="340" y="239">6</text>
          <text x="340" y="175">2</text>
          <text x="340" y="111">3</text>
          <text x="340" y="47">6</text>
          <text x="520" y="239">6</text>
          <text x="520" y="175">2</text>
          <text x="520" y="111">6</text>
          <text x="520" y="47">3</text>
          <path class="map" d="M190.5 102L319.5 230"/>
          <path class="map" d="M190.5 166L319.5 102"/>
          <path class="map" d="M190.5 230L319.5 166"/>
          <path class="map" d="M360.5 38L499.5 102"/>
          <path class="map" d="M360.5 102L499.5 38"/>
          <path class="map" d="M360.5 166L499.5 166"/>
          <path class="map" d="M360.5 230L499.5 230"/>
          <text class="label" x="170" y="288">f′</text>
          <text class="label" x="430" y="288">g′</text>
          <g transform="translate(0 330)">
          <text x="20" y="239">6</text>
          <text x="20" y="175">6</text>
          <text x="170" y="239">2</text>
          <text x="170" y="175">3</text>
          <text x="170" y="111">6</text>
          <path class="ref" d="M40.5 230L94.9 207.6M94.9 207.6L149.5 166M94.9 207.6L149.5 230"/>
          <path class="ref" d="M40.5 166L149.5 102"/>
          <text x="350" y="239">6</text>
          <text x="350" y="175">2</text>
          <text x="350" y="111">6</text>
          <text x="350" y="47">3</text>
          <path class="map" d="M190.5 102L329.5 230"/>
          <path class="map" d="M190.5 166L329.5 38"/>
          <path class="map" d="M190.5 230L329.5 166"/>
          <text class="label" x="200" y="288">g′ ∘ f′</text>
          </g>
          </svg>
        <figcaption>
          composing layouts with tuple morphisms: refining <i>f</i> and <i>g</i> along a mutual
          refinement gives composable morphisms <i>f</i>′ and <i>g</i>′, whose composite encodes
          <i>B</i> ∘ <i>A</i>. from
          <a href="/writing/categorical-foundations-for-cute-layouts">Categorical Foundations for CuTe Layouts</a>.
        </figcaption>
      </figure>
    </section>

    <section class="writing">
      <h2>writing</h2>
      <article>
        <h3><a href="/writing/categorical-foundations-for-cute-layouts">Categorical Foundations for CuTe Layouts</a></h3>
        <p class="meta">with jack carlisle, jay shah and paul vankoughnett. originally published on colfax research, september 2025.</p>
        <p class="body">
          an overview of our paper, which gives CUTLASS's CuTe layouts and their algebra a
          mathematical foundation in category theory.
          <a href="https://arxiv.org/abs/2601.05972" target="_blank" rel="noopener">read the paper on arxiv</a>
        </p>
      </article>
    </section>

    <section class="background">
      <div>
        <h2>mathematics</h2>
        <p class="body">
          i'm a mathematician by training. my work was in homotopy theory, specifically
          algebraic K-theory and higher category theory.
        </p>
        <a class="more" href="/math">more about my math background</a>
      </div>
      <div>
        <h2>conducting</h2>
        <p class="body">
          i'm also a professional orchestral conductor. i founded and direct the
          <a href="https://www.orchestrabookclub.org" target="_blank" rel="noopener">orchestra book club</a>,
          and studied conducting with marin alsop at the peabody conservatory.
        </p>
        <a class="more" href="/music">more about my music</a>
      </div>
    </section>
  </div>
</template>

<style scoped>
/* Colors and fonts come from the theme (custom.css); text, font and size are inherited from body. */
.home {
  --ink-2: rgba(40, 38, 35, 0.72);
  --ink-3: rgba(40, 38, 35, 0.45);
  --rule: rgba(139, 122, 184, 0.22);

  max-width: 1152px;
  margin: 0 auto;
  padding: 56px 24px 0;  /* VPHome's own margin-bottom spaces the footer */
}

@media (min-width: 640px) { .home { padding: 72px 48px 0; } }
@media (min-width: 960px) { .home { padding: 96px 64px 0; } }

/* Intro ------------------------------------------------------------------ */

.intro {
  display: grid;
  gap: 48px;
  align-items: center;
}

@media (min-width: 960px) {
  .intro { grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 64px; }
}

.name {
  font-optical-sizing: auto;
  font-weight: 500;
  font-size: clamp(3.25rem, 8vw, 5.5rem);
  line-height: 0.98;
  letter-spacing: -0.02em;
  margin: 0;
}

.role {
  font-size: clamp(1.2rem, 2.2vw, 1.45rem);
  line-height: 1.5;
  color: var(--ink-2);
  margin: 24px 0 0;
  max-width: 34ch;
}

a {
  color: var(--vp-c-brand-darker);
  text-decoration: underline;
  text-decoration-color: var(--rule);
  text-underline-offset: 3px;
  transition: text-decoration-color 0.15s;
}
a:hover { text-decoration-color: currentColor; }
a:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 3px; border-radius: 2px; }

.actions { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 36px; }

.btn {
  font-family: var(--font-sans);
  font-size: 15px;
  font-weight: 500;
  line-height: 1;
  padding: 12px 20px;
  border-radius: 6px;
  border: 1px solid var(--rule);
  color: var(--vp-c-text-1);
  text-decoration: none;
  transition: background-color 0.15s, border-color 0.15s;
}
.btn:hover { border-color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); }
.btn.primary { background: var(--vp-c-brand-darker); border-color: var(--vp-c-brand-darker); color: #fff; }
.btn.primary:hover { background: var(--vp-c-brand-dark); border-color: var(--vp-c-brand-dark); }

/* Hero figure ------------------------------------------------------------ */

.hero-figure {
  margin: 0;
  width: 100%;
  max-width: 540px;
}
@media (min-width: 960px) { .hero-figure { justify-self: end; } }

.diagram {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}

.diagram text {
  font-size: 26px;
  font-weight: 600;
  text-anchor: middle;
  fill: var(--vp-c-text-1);
}
.diagram .label { font-size: 24px; font-weight: 400; font-style: italic; }

.diagram path { fill: none; stroke-width: 2; }
.diagram .ref { stroke: var(--vp-c-brand-1); }
.diagram .map { stroke: var(--vp-c-brand-darker); marker-start: url(#hero-tail); marker-end: url(#hero-head); }
.diagram marker path { stroke: var(--vp-c-brand-darker); stroke-linecap: round; stroke-linejoin: round; }

.hero-figure figcaption {
  font-family: var(--font-sans);
  font-size: 13px;
  line-height: 1.5;
  color: var(--ink-3);
  margin-top: 14px;
}
.hero-figure figcaption a { color: inherit; }

/* Writing & background --------------------------------------------------- */

.writing,
.background {
  padding-top: 40px;
  border-top: 1px solid var(--rule);
}
.writing { margin-top: 96px; }
.background { margin-top: 72px; display: grid; gap: 40px; }

@media (min-width: 768px) {
  .background { grid-template-columns: 1fr 1fr; gap: 64px; }
}

h2 {
  font-size: 1.4rem;
  font-weight: 600;
  line-height: 1.3;
  margin: 0 0 10px;
}

.writing h3 {
  font-size: clamp(1.35rem, 2.6vw, 1.7rem);
  font-weight: 500;
  line-height: 1.25;
  margin: 18px 0 6px;
}
.writing h3 a { color: var(--vp-c-text-1); }
.writing h3 a:hover { color: var(--vp-c-brand-darker); }

.meta {
  font-family: var(--font-sans);
  font-size: 14.5px;
  color: var(--ink-3);
  margin: 0 0 10px;
}

.body {
  font-size: 1.1rem;
  line-height: 1.7;
  color: var(--ink-2);
  margin: 0;
  max-width: 60ch;
}
.background .body { margin-bottom: 12px; max-width: 40ch; }

.more {
  font-family: var(--font-sans);
  font-size: 15px;
}
</style>
