"""Generate the homepage tuple-morphism diagram as compact SVG markup.

Redrawn from the composition example in "Categorical Foundations for CuTe Layouts":
f' and g' chained on top, their composite g' o f' below. Entries are listed
bottom to top, as in the paper. Styling (font, colors, stroke) lives in CSS.

Usage: python3 scripts/gen_home_diagram.py, then paste the output over the <svg class="diagram"> in docs/.vitepress/theme/components/HomePage.vue.
"""
import math

ROW, BASE = 64, 230
def y(i): return BASE - ROW * i
def half(label): return 9 + 7.5 * len(str(label))
def f(v): return f'{v:.1f}'.rstrip('0').rstrip('.')

def num(x, i, label):
    return f'<text x="{f(x)}" y="{f(y(i) + 9)}">{label}</text>'

def mapsto(x1, i1, l1, x2, i2, l2):
    ax, ay = x1 + half(l1) + 4, y(i1)
    bx, by = x2 - half(l2) - 4, y(i2)
    return f'<path class="map" d="M{f(ax)} {f(ay)}L{f(bx)} {f(by)}"/>'

def refine(x0, i0, l0, x1, leaves):
    ax, ay = x0 + half(l0) + 4, y(i0)
    if len(leaves) == 1:
        i, l = leaves[0]
        return f'<path class="ref" d="M{f(ax)} {f(ay)}L{f(x1 - half(l) - 4)} {f(y(i))}"/>'
    mean = sum(y(i) for i, _ in leaves) / len(leaves)
    bx, by = ax + (x1 - ax) * 0.42, ay + (mean - ay) * 0.7
    d = f'M{f(ax)} {f(ay)}L{f(bx)} {f(by)}' + ''.join(f'M{f(bx)} {f(by)}L{f(x1 - half(l) - 4)} {f(y(i))}' for i, l in leaves)
    return f'<path class="ref" d="{d}"/>'

def label(x, text):
    return f'<text class="label" x="{f(x)}" y="{BASE + 58}">{text}</text>'

c0, c1, c2, c3 = 20, 170, 340, 520     # top row: refinement, f', g'
k3 = 350                                # bottom row: target of g' o f'

# Shared left half: the domain (6, 6) refined to (2, 3, 6).
shared = (num(c0, 0, 6) + num(c0, 1, 6) + num(c1, 0, 2) + num(c1, 1, 3) + num(c1, 2, 6)
          + refine(c0, 0, 6, c1, [(1, 3), (0, 2)]) + refine(c0, 1, 6, c1, [(2, 6)]))

top = (num(c2, 0, 6) + num(c2, 1, 2) + num(c2, 2, 3) + num(c2, 3, 6)
       + num(c3, 0, 6) + num(c3, 1, 2) + num(c3, 2, 6) + num(c3, 3, 3)
       + mapsto(c1, 2, 6, c2, 0, 6) + mapsto(c1, 1, 3, c2, 2, 3) + mapsto(c1, 0, 2, c2, 1, 2)
       + mapsto(c2, 3, 6, c3, 2, 6) + mapsto(c2, 2, 3, c3, 3, 3) + mapsto(c2, 1, 2, c3, 1, 2) + mapsto(c2, 0, 6, c3, 0, 6)
       + label(c1, 'f′') + label((c2 + c3) / 2, 'g′'))

bottom = (num(k3, 0, 6) + num(k3, 1, 2) + num(k3, 2, 6) + num(k3, 3, 3)
          + mapsto(c1, 2, 6, k3, 0, 6) + mapsto(c1, 1, 3, k3, 3, 3) + mapsto(c1, 0, 2, k3, 1, 2)
          + label(c1 + 30, 'g′ ∘ f′'))

markers = ('<marker id="hero-tail" viewBox="-1 -9 2 18" markerWidth="2" markerHeight="18" markerUnits="userSpaceOnUse" orient="auto"><path d="M0-8V8"/></marker>'
           '<marker id="hero-head" viewBox="-14 -8 16 16" markerWidth="16" markerHeight="16" markerUnits="userSpaceOnUse" orient="auto"><path d="M-12-6.5L0 0-12 6.5"/></marker>')

svg = ('<svg class="diagram" viewBox="0 -20 540 640" role="img" aria-label="Tuple morphism diagrams: '
       'f prime and g prime chained together, and below them their composite g prime after f prime.">'
       f'<defs>{markers}</defs>'
       f'{shared}{top}'
       f'<g transform="translate(0 330)">{shared}{bottom}</g>'
       '</svg>')
print(svg)
