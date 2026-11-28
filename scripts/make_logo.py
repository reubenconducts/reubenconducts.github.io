"""Build the site logo: Newsreader italic lowercase r, reversed out of a lavender tile.

The glyph is converted to an outline so the SVG doesn't depend on any font.
Usage: uv run --with fonttools python scripts/make_logo.py <Newsreader-Italic[opsz,wght].ttf> docs/public/favicon.svg
(font: https://github.com/google/fonts/tree/main/ofl/newsreader). The same SVG is the nav logo;
favicon.ico and apple-touch-icon.png are rasterized from it.
"""
import sys
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen

font_path, out = sys.argv[1], sys.argv[2]
TILE, LETTER = '#695795', '#faf9f6'   # site's deep lavender and off-white
TARGET_H = 58                          # glyph height on the 100-unit canvas
NUDGE_X = 3                            # optical centering: the stem carries the weight, not the ball terminal

font = instantiateVariableFont(TTFont(font_path), {'opsz': 72, 'wght': 500})
gs = font.getGlyphSet()
name = font.getBestCmap()[ord('r')]

bp = BoundsPen(gs); gs[name].draw(bp)
xmin, ymin, xmax, ymax = bp.bounds
s = TARGET_H / (ymax - ymin)
cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
# Font units are y-up; flip, scale, and center the glyph's box on (50, 50).
t = (s, 0, 0, -s, 50 + NUDGE_X - cx * s, 50 + cy * s)

pen = SVGPathPen(gs, ntos=lambda v: f'{v:.2f}'.rstrip('0').rstrip('.'))
gs[name].draw(TransformPen(pen, t))

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <rect width="100" height="100" rx="22" fill="{TILE}"/>
  <path fill="{LETTER}" d="{pen.getCommands()}"/>
</svg>
'''
open(out, 'w').write(svg)
print(out, f'glyph {name}, {len(svg)} bytes')
