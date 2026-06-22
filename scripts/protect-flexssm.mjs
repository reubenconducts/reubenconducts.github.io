#!/usr/bin/env node
/**
 * protect-flexssm.mjs — wrap the built FlexSSM section in a StatiCrypt
 * shared-password prompt, in place, after `vitepress build`.
 *
 * ⚠️  THIS IS A SPEED BUMP, NOT REAL SECURITY.
 * VitePress also compiles each page's content into JS chunks under
 * docs/.vitepress/dist/assets/flexssm_*.md.*.js. Those stay readable on
 * GitHub Pages regardless of this prompt, so a visitor who opens devtools can
 * still read the content. This only deters someone who loads a /flexssm/ URL
 * directly. For genuine protection, gate at the host layer (e.g. Cloudflare
 * Access) instead.
 *
 * Password: read from the STATICRYPT_PASSWORD env var — NEVER hard-coded here,
 * because this repo is public. Set it as a GitHub Actions secret for CI and as
 * an env var for local builds. If it is unset, encryption is skipped and
 * FlexSSM ships PUBLIC (with a loud warning).
 */
import { spawnSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '..')
const distRoot = resolve(root, 'docs/.vitepress/dist')
const flexssmDir = join(distRoot, 'flexssm')

// Non-secret, pinned salt → reproducible builds, no .staticrypt.json written.
// The salt is not a password; it is safe to keep in source.
const SALT = 'f53e7b30d7429597a776641acf5a8815'

const yellow = (s) => `\x1b[33m${s}\x1b[0m`
const green = (s) => `\x1b[32m${s}\x1b[0m`

if (!process.env.STATICRYPT_PASSWORD) {
  console.warn(yellow('[protect-flexssm] STATICRYPT_PASSWORD not set — skipping encryption.'))
  console.warn(yellow('[protect-flexssm] ⚠️  FlexSSM will ship PUBLIC in this build.'))
  process.exit(0)
}
if (!existsSync(flexssmDir)) {
  console.error(`[protect-flexssm] ${flexssmDir} not found — run "npm run docs:build" first.`)
  process.exit(1)
}

const bin = join(root, 'node_modules/.bin/staticrypt')
const useLocal = existsSync(bin)
const cmd = useLocal ? bin : 'npx'
const lead = useLocal ? [] : ['staticrypt']

// `staticrypt <dir> -r -d <distRoot>` writes the encrypted tree back under
// <distRoot>/flexssm/, i.e. in place. The password is taken from
// STATICRYPT_PASSWORD in the env, so it never appears in argv or CI logs.
const args = [
  ...lead,
  flexssmDir,
  '--recursive',
  '--directory', distRoot,
  '--config', 'false',
  '--salt', SALT,
  '--short',
  '--remember', '30',
  '--template-title', 'FlexSSM — protected',
  '--template-instructions', 'This section is password-protected. Enter the shared password to continue.',
  '--template-button', 'Unlock',
]

const res = spawnSync(cmd, args, { stdio: 'inherit', env: process.env })
if (res.status !== 0) {
  console.error('[protect-flexssm] staticrypt exited with an error.')
  process.exit(res.status ?? 1)
}

// Verify every FlexSSM HTML file is now a StatiCrypt page — fail loudly
// otherwise, so a silent miss never ships unprotected.
const htmlFiles = []
const walk = (dir) => {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, entry.name)
    if (entry.isDirectory()) walk(p)
    else if (entry.name.endsWith('.html')) htmlFiles.push(p)
  }
}
walk(flexssmDir)

const unprotected = htmlFiles.filter(
  (f) => !readFileSync(f, 'utf8').includes('staticrypt-html'),
)
if (unprotected.length) {
  console.error('[protect-flexssm] These files were NOT encrypted:')
  for (const f of unprotected) console.error('  ' + f)
  process.exit(1)
}

console.log(green(`[protect-flexssm] ✓ ${htmlFiles.length} FlexSSM pages gated (speed bump).`))
