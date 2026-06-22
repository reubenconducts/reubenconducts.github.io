// Sidebar for the FlexSSM documentation section (/flexssm/).
// Mirrors the ptx-sidebar.ts pattern; registered in config.mts under sidebar['/flexssm/'].

export default [
  { text: 'Overview', link: '/flexssm/' },
  {
    text: 'Getting Started',
    collapsed: false,
    items: [
      { text: 'Installation', link: '/flexssm/getting-started/installation' },
      { text: 'Quickstart', link: '/flexssm/getting-started/quickstart' },
    ],
  },
  {
    text: 'Concepts',
    collapsed: false,
    items: [
      { text: 'The Recurrence Model', link: '/flexssm/concepts/recurrence-model' },
      { text: 'Admissibility', link: '/flexssm/concepts/admissibility' },
      { text: 'The Chunkwise Form', link: '/flexssm/concepts/chunkwise-form' },
      { text: 'Composability', link: '/flexssm/concepts/composability' },
    ],
  },
  {
    text: 'Authoring Guide',
    collapsed: false,
    items: [
      { text: 'The Two Doors', link: '/flexssm/authoring/two-doors' },
      { text: 'DSL Reference', link: '/flexssm/authoring/dsl-reference' },
      { text: 'Authoring Extras', link: '/flexssm/authoring/extras' },
      { text: 'The Faithfulness Gate', link: '/flexssm/authoring/faithfulness-gate' },
    ],
  },
  {
    text: 'Architecture',
    collapsed: true,
    items: [
      { text: 'The Pipeline', link: '/flexssm/architecture/pipeline' },
      { text: 'The Kernel Spec', link: '/flexssm/architecture/the-spec' },
      { text: 'The Engine', link: '/flexssm/architecture/the-engine' },
      { text: 'The Reference Backend', link: '/flexssm/architecture/the-reference' },
    ],
  },
  {
    text: 'Kernel Internals',
    collapsed: true,
    items: [
      { text: 'The Phase Spine', link: '/flexssm/kernel/phase-spine' },
      { text: 'The Derivation Stack', link: '/flexssm/kernel/derivation-stack' },
      { text: 'SM100 / Blackwell', link: '/flexssm/kernel/sm100' },
    ],
  },
  {
    text: 'Variant Zoo',
    collapsed: true,
    items: [
      { text: 'The Zoo', link: '/flexssm/variants/zoo' },
      { text: 'Cookbook', link: '/flexssm/variants/cookbook' },
    ],
  },
  {
    text: 'API Reference',
    collapsed: true,
    items: [
      { text: 'Frontend', link: '/flexssm/api/frontend' },
      { text: 'Engine', link: '/flexssm/api/engine' },
    ],
  },
  {
    text: 'Advanced Theory',
    collapsed: true,
    items: [
      { text: 'Characterization Theorem', link: '/flexssm/theory/characterization' },
      { text: 'The BCH Bridge', link: '/flexssm/theory/bch-bridge' },
      { text: 'Cross-SM Scan', link: '/flexssm/theory/cross-sm-scan' },
    ],
  },
  { text: 'Glossary', link: '/flexssm/glossary/' },
]
