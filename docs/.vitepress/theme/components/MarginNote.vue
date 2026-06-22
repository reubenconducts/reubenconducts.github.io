<template>
  <span
    ref="refEl"
    class="margin-note-ref"
    @mouseenter="onEnter"
    @mouseleave="onLeave"
  >{{ number }}</span>
  <Teleport v-if="isMounted" to="body">
    <span ref="noteEl" class="margin-note-body">
      <span class="margin-note-number">{{ number }}</span>
      <slot />
    </span>
  </Teleport>
</template>

<script setup>
import { ref, onMounted, onUnmounted, nextTick } from 'vue'

const props = defineProps({
  number: { type: [String, Number], default: '*' },
  right: { type: Boolean, default: false }
})

const refEl = ref(null)
const noteEl = ref(null)
const isMounted = ref(false)
const NOTE_WIDTH = 210
const BREAKPOINT = 1280

function getContentEl() {
  return document.querySelector('.vp-doc') || document.querySelector('article') || document.body
}

function positionWide() {
  const refRect = refEl.value.getBoundingClientRect()
  const contentRect = getContentEl().getBoundingClientRect()
  const top = refRect.top + window.scrollY
  const left = props.right
    ? contentRect.right + window.scrollX + 24
    : contentRect.left + window.scrollX - NOTE_WIDTH - 24

  Object.assign(noteEl.value.style, {
    display: 'block',
    position: 'absolute',
    top: `${top}px`,
    left: `${left}px`,
    width: `${NOTE_WIDTH}px`,
    right: 'auto',
    transform: 'none',
    background: 'none',
    border: 'none',
    borderRadius: '0',
    padding: '0',
    boxShadow: 'none',
    zIndex: '10',
    pointerEvents: 'none',
  })
}

function hideNote() {
  if (noteEl.value) noteEl.value.style.display = 'none'
}

function onEnter() {
  if (!noteEl.value || window.innerWidth >= BREAKPOINT) return
  const refRect = refEl.value.getBoundingClientRect()
  Object.assign(noteEl.value.style, {
    display: 'block',
    position: 'fixed',
    top: '50%',
    left: 'auto',
    right: '1rem',
    width: '200px',
    transform: 'translateY(-50%)',
    background: 'var(--vp-c-bg-soft)',
    border: '1px solid var(--vp-c-divider)',
    borderRadius: '8px',
    padding: '0.75rem',
    boxShadow: '0 4px 12px rgba(0,0,0,0.15)',
    zIndex: '100',
    pointerEvents: 'auto',
  })
}

function onLeave() {
  if (window.innerWidth < BREAKPOINT) hideNote()
}

function onResize() {
  if (!noteEl.value) return
  if (window.innerWidth >= BREAKPOINT) {
    positionWide()
  } else {
    hideNote()
  }
}

onMounted(async () => {
  isMounted.value = true
  await nextTick()
  if (window.innerWidth >= BREAKPOINT) {
    positionWide()
  } else {
    hideNote()
  }
  window.addEventListener('resize', onResize)
})

onUnmounted(() => {
  window.removeEventListener('resize', onResize)
})
</script>

<style scoped>
.margin-note-ref {
  color: var(--vp-c-brand-1);
  font-size: 0.8em;
  vertical-align: super;
  margin: 0 0.1em;
  cursor: default;
}

@media (max-width: 1279px) {
  .margin-note-ref {
    cursor: pointer;
  }
}
</style>

<style>
.margin-note-body {
  display: none;
  font-size: 0.82rem;
  line-height: 1.55;
  color: var(--vp-c-text-2);
  font-family: var(--vp-font-family-base);
}

.margin-note-body .margin-note-number {
  color: var(--vp-c-brand-1);
  font-weight: 600;
  margin-right: 0.3em;
}
</style>
