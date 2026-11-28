// theme-without-fonts: skip the default theme's Inter, which this site doesn't use
import DefaultTheme from 'vitepress/theme-without-fonts'
import '@fontsource/maple-mono/400.css'
import '@fontsource/maple-mono/400-italic.css'
import '@fontsource/maple-mono/600.css'
import '@fontsource/maple-mono/700.css'
import './custom.css'
import { highlightSass, highlightPTX } from './sassHighlight'
import { onMounted, watch } from 'vue'
import { useRoute } from 'vitepress'
import MarginNote from './components/MarginNote.vue'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('MarginNote', MarginNote)
  },
  setup() {
    const route = useRoute()

    const runHighlighters = () => {
      highlightSass()
      highlightPTX()
    }

    // FlexSSM docs use a conventional right-hand "On this page" outline; tag the
    // <body> so custom.css can scope that layout to /flexssm/ pages only.
    const syncSection = () => {
      if (typeof document === 'undefined') return
      document.body.classList.toggle('flexssm-section', route.path.startsWith('/flexssm/'))
    }

    onMounted(() => {
      runHighlighters()
      syncSection()
    })

    watch(() => route.path, () => {
      setTimeout(runHighlighters, 100)
      syncSection()
    })
  }
}
