import { defineConfig } from 'vitepress'
import mathjax3 from 'markdown-it-mathjax3'
import container from 'markdown-it-container'
import { getMathJaxMacrosString, mathjaxMacros } from './mathjax-macros.mts'
import ptxSidebar from './ptx-sidebar'
import flexssmSidebar from './flexssm-sidebar'

const customElements = [
  'mjx-container',
  'mjx-assistive-mml',
  'math',
  'maction',
  'maligngroup',
  'malignmark',
  'menclose',
  'merror',
  'mfenced',
  'mfrac',
  'mi',
  'mlongdiv',
  'mmultiscripts',
  'mn',
  'mo',
  'mover',
  'mpadded',
  'mphantom',
  'mroot',
  'mrow',
  'ms',
  'mscarries',
  'mscarry',
  'mscarries',
  'msgroup',
  'mstack',
  'mlongdiv',
  'msline',
  'mstack',
  'mspace',
  'msqrt',
  'msrow',
  'mstack',
  'mstack',
  'mstyle',
  'msub',
  'msup',
  'msubsup',
  'mtable',
  'mtd',
  'mtext',
  'mtr',
  'munder',
  'munderover',
  'semantics',
  'math',
  'mi',
  'mn',
  'mo',
  'ms',
  'mspace',
  'mtext',
  'menclose',
  'merror',
  'mfenced',
  'mfrac',
  'mpadded',
  'mphantom',
  'mroot',
  'mrow',
  'msqrt',
  'mstyle',
  'mmultiscripts',
  'mover',
  'mprescripts',
  'msub',
  'msubsup',
  'msup',
  'munder',
  'munderover',
  'none',
  'maligngroup',
  'malignmark',
  'mtable',
  'mtd',
  'mtr',
  'mlongdiv',
  'mscarries',
  'mscarry',
  'msgroup',
  'msline',
  'msrow',
  'mstack',
  'maction',
  'semantics',
  'annotation',
  'annotation-xml'
]

export default defineConfig({
  title: 'reuben stern',
  description: 'gpu kernel engineer and research scientist at colfax international',
  base: '/',
  appearance: false,

  themeConfig: {
    logo: '/favicon.svg',
    nav: [
      { text: 'home', link: '/' },
      { text: 'about', link: '/about' },
      { text: 'music', link: '/music' },
      { text: 'math',  link: '/math'  },
    ],

    outline: {
      level: [2, 4],
      label: 'on this page'
    },

    sidebar: {
      '/ptx/': ptxSidebar,
      '/flexssm/': flexssmSidebar
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/reubenconducts' }
    ],

    footer: {
      message: 'built with VitePress',
      copyright: 'copyright © reuben stern'
    }
  },

  markdown: {
    lineNumbers: true,
    theme: {
      light: 'catppuccin-latte',
      dark: 'catppuccin-latte'
    },
    codeTransformers: [
      {
        name: 'custom-asm-highlighter',
        preprocess(code, options) {
          if (options.lang === 'sass' || options.lang === 'sass-asm' || options.lang === 'ptx') {
            // Tell Shiki to treat it as plaintext so we can style it ourselves
            options.lang = 'text'
          }
          return code
        }
      }
    ],
    config: (md) => {
      md.use(mathjax3, {
        tex: {
          macros: mathjaxMacros,
          packages: {'[+]': ['ams', 'boldsymbol', 'newcommand', 'configmacros', 'action', 'unicode']}
          // Available packages: base, ams, amscd, bbox, boldsymbol, braket, bussproofs,
          // cancel, cases, centernot, color, colortbl, empheq, enclose, extpfeil,
          // gensymb, html, mathtools, mhchem, newcommand, noerrors, noundefined,
          // physics, textcomp, textmacros, unicode, verb, configmacros, tagformat, etc.
        }
      })

      // Register custom containers
      const containerTypes = ['definition', 'theorem', 'lemma', 'proposition', 'corollary', 'example', 'aside']

      containerTypes.forEach(type => {
        md.use(container, type, {
          render: (tokens: any[], idx: number) => {
            const token = tokens[idx]
            const info = token.info.trim().slice(type.length).trim()
            if (token.nesting === 1) {
              // A title that already names the block ("Theorem", "theorem a") is shown as-is, unnumbered.
              const title = info.toLowerCase()
              const named = title === type || title.startsWith(type + ' ')
              return `<div class="custom-block ${type}${named ? ' named' : ''}"><p class="custom-block-title">${info}</p>\n`
            } else {
              return '</div>\n'
            }
          }
        })
      })
    }
  },

  vue: {
    template: {
      compilerOptions: {
        isCustomElement: (tag) => customElements.includes(tag)
      }
    }
  },

  head: [
    // Newsreader (text) and IBM Plex Sans (UI) from Google Fonts; Maple Mono is self-hosted.
    ['link', { rel: 'preconnect', href: 'https://fonts.googleapis.com' }],
    ['link', { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' }],
    ['link', { rel: 'stylesheet', href: 'https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,400;1,6..72,600&family=IBM+Plex+Sans:wght@400;500&display=swap' }],
    ['link', { rel: 'icon', href: '/favicon.ico', sizes: '32x32' }],
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
    ['link', { rel: 'apple-touch-icon', href: '/apple-touch-icon.png' }],
    [
      'script',
      {},
      `
      window.MathJax = {
        tex: {
          inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
          displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
          packages: {'[+]': ['ams', 'newcommand', 'configmacros', 'action', 'unicode']},
          macros: ${getMathJaxMacrosString()}
        },
        svg: {
          fontCache: 'global'
        }
      };
      `
    ],
    [
      'script',
      {
        async: true,
        src: 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js'
      }
    ]
  ]
})
