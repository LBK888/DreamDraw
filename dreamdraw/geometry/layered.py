"""Layered colour paths: flat fills under ink strokes. No object taxonomy.

One path is one closed fill region or one continuous pen stroke, stored as an
arc-length polyline in normalized [0,1] canvas coordinates. Painting goes by
depth layer (-1 backdrop, 0 subject, +1 in front); within a layer fills are
painted largest-first, then strokes, so only the coarse layer has to be
learned. SVG export writes true vector paths only.
"""
from dataclasses import dataclass, field, asdict
import json
import math
import re
from xml.sax.saxutils import escape
import numpy as np

SCHEMA = 'dreamdraw-layered-paths/1'


@dataclass
class Path:
    kind: str                  # 'fill' or 'stroke'
    xy: list                   # [[x, y], ...] in [0, 1]
    color: str = '#242923'
    width: float = .004        # stroke width (normalized); ignored for fills
    closed: bool = False
    depth: int = 0             # coarse layer: -1 behind, 0 subject, +1 in front

    def array(self):
        return np.asarray(self.xy, dtype=np.float64)


@dataclass
class LayeredDrawing:
    paths: list
    metadata: dict = field(default_factory=dict)
    schema: str = SCHEMA

    def validate(self):
        if self.schema != SCHEMA:
            raise ValueError(f'Unsupported schema: {self.schema}')
        if not self.paths or len(self.paths) > 4096:
            raise ValueError('Drawing needs 1..4096 paths')
        for p in self.paths:
            if p.kind not in ('fill', 'stroke'):
                raise ValueError('Path kind must be fill or stroke')
            if not re.fullmatch(r'#[0-9a-fA-F]{6}', p.color):
                raise ValueError('Colour must be six-digit hex')
            xy = p.array()
            if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
                raise ValueError('Path needs >=2 finite points')
            if xy.min() < -1e-9 or xy.max() > 1+1e-9:
                raise ValueError('Coordinates must lie in [0,1]')
            if not math.isfinite(p.width) or not 0 < p.width <= .1:
                raise ValueError('Invalid stroke width')
            if p.kind == 'fill' and (not p.closed or len(xy) < 3):
                raise ValueError('Fill paths must be closed polygons')
            if not isinstance(p.depth, int) or isinstance(p.depth, bool) or not -2 <= p.depth <= 2:
                raise ValueError('Depth layer must be an integer in -2..2')
        json.dumps(self.metadata, allow_nan=False)
        return self

    def painted(self):
        """Painter's order: depth layers back to front; in each layer fills by
        descending area, then strokes by length."""
        out = []
        for depth in sorted({p.depth for p in self.paths}):
            layer = [p for p in self.paths if p.depth == depth]
            fills = sorted((p for p in layer if p.kind == 'fill'), key=lambda p: -polygon_area(p.array()))
            strokes = sorted((p for p in layer if p.kind == 'stroke'), key=lambda p: -polyline_length(p.array()))
            out += fills+strokes
        return out

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls([Path(**p) for p in data['paths']], data.get('metadata', {}), data['schema']).validate()


def polygon_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return abs(float(np.sum(x*np.roll(y, -1)-y*np.roll(x, -1))))/2


def polyline_length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def _smooth_d(xy, closed):
    """Catmull-Rom through samples -> cubic Beziers (C1-continuous SVG path)."""
    n = len(xy)
    fmt = lambda p: f'{p[0]:.5f},{p[1]:.5f}'
    if n == 2:
        return 'M' + fmt(xy[0]) + ' L' + fmt(xy[1])
    pts = xy[:-1] if closed and np.linalg.norm(xy[0]-xy[-1]) < 1e-9 else xy
    m = len(pts)
    d = 'M' + fmt(pts[0])
    last = m if closed else m-1
    for i in range(last):
        p0 = pts[(i-1) % m] if (closed or i > 0) else pts[i]
        p1, p2 = pts[i], pts[(i+1) % m]
        p3 = pts[(i+2) % m] if (closed or i+2 < m) else p2
        c1 = np.clip(p1+(p2-p0)/6, 0, 1)
        c2 = np.clip(p2-(p3-p1)/6, 0, 1)
        d += ' C' + ' '.join(fmt(p) for p in (c1, c2, p2))
    return d + (' Z' if closed else '')


def outline_style(p):
    """Ink outline for a fill: same hue, darker; width grows with region size.
    Generic vector styling (an SVG stroke on the fill path), no subject rules."""
    c = color_rgb(p.color)
    return hex_color(c*.55), .0025+.004*math.sqrt(polygon_area(p.array()))


def outer_only(drawing):
    """fill_outline='outer' (preferred by raters over outlines between every fill): ink only where paint
    meets the paper, none between neighbouring fills. Drawn as an underlay: every fill first as an
    ink shape with a stroke twice the usual width, then all paths as usual without fill strokes, so
    the fills on top hide the ink everywhere except a band outside the painted area. Posterized
    shading (several patches of one skin tone) then reads as flat colour, while light fills on the
    white page still get an edge."""
    return drawing.metadata.get('fill_outline') == 'outer'


# How drawings made for fill outlines are shown to people (studio and its SVG): ink only at the
# paper. The training-data measures kept fill_outline=True, the look their thresholds were set on.
DISPLAY_OUTLINE = 'outer'


def shown(drawing):
    """The drawing as people see it: fill_outline=True becomes DISPLAY_OUTLINE (other modes kept)."""
    if drawing.metadata.get('fill_outline') is True:
        return LayeredDrawing(drawing.paths, dict(drawing.metadata, fill_outline=DISPLAY_OUTLINE))
    return drawing


def to_svg(drawing: LayeredDrawing, size=512, background=None):
    drawing.validate()
    outline = bool(drawing.metadata.get('fill_outline'))
    outer = outer_only(drawing)
    parts = []
    if background:
        parts.append(f'<rect width="1" height="1" fill="{background}"/>')
    if outer:
        for p in drawing.painted():
            if p.kind == 'fill':
                ink, w = outline_style(p)
                parts.append(f'<path d="{_smooth_d(p.array(), p.closed)}" fill="{ink}" stroke="{ink}" stroke-width="{2*w:.5f}"/>')
    for p in drawing.painted():
        d = _smooth_d(p.array(), p.closed)
        if p.kind == 'fill' and outline and not outer:
            ink, w = outline_style(p)
            parts.append(f'<path d="{d}" fill="{p.color}" stroke="{ink}" stroke-width="{w:.5f}"/>')
        elif p.kind == 'fill':
            parts.append(f'<path d="{d}" fill="{p.color}" stroke="none"/>')
        else:
            parts.append(f'<path d="{d}" fill="none" stroke="{p.color}" stroke-width="{p.width:.5f}"/>')
    meta = escape(json.dumps(drawing.metadata, ensure_ascii=False, allow_nan=False))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1" width="{size}" height="{size}">'
            f'<metadata>{meta}</metadata><g stroke-linecap="round" stroke-linejoin="round">'
            + ''.join(parts) + '</g></svg>')


def render(drawing: LayeredDrawing, size=256, supersample=3, background='white'):
    """Preview/evaluation raster of the vector (PIL). Not used for generation."""
    from PIL import Image, ImageDraw
    big = size*supersample
    im = Image.new('RGB', (big, big), background)
    pen = ImageDraw.Draw(im)
    outline = bool(drawing.metadata.get('fill_outline'))
    outer = outer_only(drawing)
    if outer:                                       # ink underlay, hidden by the fills except at the paper
        for p in drawing.painted():
            if p.kind == 'fill':
                xy = [tuple(v*(big-1) for v in q) for q in p.xy]
                ink, w = outline_style(p)
                pen.polygon(xy, fill=ink)
                pen.line(xy+[xy[0]], fill=ink, width=max(1, round(2*w*big)), joint='curve')
    for p in drawing.painted():
        xy = [tuple(v*(big-1) for v in q) for q in p.xy]
        if p.kind == 'fill':
            pen.polygon(xy, fill=p.color)
            if outline and not outer:
                ink, w = outline_style(p)
                pen.line(xy+[xy[0]], fill=ink, width=max(1, round(w*big)), joint='curve')
        else:
            w = max(1, round(p.width*big))
            if p.closed:
                xy = xy+[xy[0]]
            pen.line(xy, fill=p.color, width=w, joint='curve')
            r = w/2
            for q in (xy[0], xy[-1]):
                pen.ellipse((q[0]-r, q[1]-r, q[0]+r, q[1]+r), fill=p.color)
    return im.resize((size, size), Image.LANCZOS)


TINY_SHARE = 5e-4      # a 'stray piece' covers less than 0.05% of the canvas
BROKEN_PIECES = 3      # a drawing with this many stray pieces reads as broken


VISIBLE_SHARE = 8e-5   # 4 px at 224 px: smaller islands are anti-aliasing slivers of thin tips


def paint_fragments(image, tiny_share=TINY_SHARE):
    """Connected paint regions of a raster preview on white paper (scoring only):
    components, stray pieces (components below `tiny_share` of the canvas), the visible
    ones among them (at least VISIBLE_SHARE; smaller islands are thin tips that break up
    only in the raster) and the largest component's share of all paint. Generic geometry."""
    from scipy import ndimage
    gray = np.asarray(image.convert('L'), dtype=np.float32)/255
    paint = gray < .97
    lab, n = ndimage.label(paint)
    if not n:
        return dict(components=0, stray=0, visible_stray=0, main_share=0.)
    sizes = ndimage.sum(paint, lab, range(1, n+1))
    small = sizes < tiny_share*paint.size
    return dict(components=int(n), stray=int(small.sum()), visible_stray=int((small & (sizes >= VISIBLE_SHARE*paint.size)).sum()),
                main_share=float(sizes.max()/max(paint.sum(), 1)))


def top_path_ids(drawing, size=224):
    """Index (into drawing.paths) of the path painted on top at each pixel, -1 for paper;
    same painter's order and fill outlines as render(), without anti-aliasing."""
    from PIL import Image, ImageDraw
    im = Image.new('I', (size, size), -1)
    pen = ImageDraw.Draw(im)
    index = {id(p): k for k, p in enumerate(drawing.paths)}
    outline = bool(drawing.metadata.get('fill_outline'))
    outer = outer_only(drawing)
    if outer:                                       # the ink band at the paper belongs to its fill
        for p in drawing.painted():
            if p.kind == 'fill':
                xy = [(x*(size-1), y*(size-1)) for x, y in p.xy]
                pen.polygon(xy, fill=index[id(p)])
                pen.line(xy+[xy[0]], fill=index[id(p)], width=max(1, round(2*outline_style(p)[1]*size)))
    for p in drawing.painted():
        k = index[id(p)]
        xy = [(x*(size-1), y*(size-1)) for x, y in p.xy]
        if p.kind == 'fill':
            pen.polygon(xy, fill=k)
            if outline and not outer:
                pen.line(xy+[xy[0]], fill=k, width=max(1, round(outline_style(p)[1]*size)))
        else:
            pen.line(xy+([xy[0]] if p.closed else []), fill=k, width=max(1, round(p.width*size)))
    return np.asarray(im, dtype=np.int64)


def untangle_fill(xy, max_loop=.002, rounds=8):
    """Cut small self-intersection loops off a closed outline, in vector space: where two
    non-adjacent edges cross, the outline splits into two loops at the crossing point; the
    smaller loop is dropped when its area is below `max_loop` (canvas fraction), otherwise
    the outline is left as it is. Decoded shapes sometimes twist into such loops, which
    show as specks next to the region. Returns the (possibly unchanged) point list."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    changed = False
    for _ in range(rounds):
        n = len(pts)
        if n < 4:
            break
        a, b = pts, np.roll(pts, -1, axis=0)
        d = b-a
        cross = lambda u, v: u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
        o1 = cross(d[:, None], a[None]-a[:, None])
        o2 = cross(d[:, None], b[None]-a[:, None])
        o3 = cross(d[None], a[:, None]-a[None])
        o4 = cross(d[None], b[:, None]-a[None])
        hit = (o1*o2 < 0) & (o3*o4 < 0)
        i, j = np.triu_indices(n, 2)
        keep = ~((i == 0) & (j == n-1))
        i, j = i[keep], j[keep]
        k = np.flatnonzero(hit[i, j])
        if not len(k):
            break
        i, j = int(i[k[0]]), int(j[k[0]])
        t = o3[i, j]/(o3[i, j]-o4[i, j])            # crossing point on edge i
        x = a[i]+t*d[i]
        loop1 = np.vstack([x[None], pts[i+1:j+1]])
        loop2 = np.vstack([pts[:i+1], x[None], pts[j+1:]])
        a1, a2 = abs(polygon_area(loop1)), abs(polygon_area(loop2))
        small, big = (loop1, loop2) if a1 < a2 else (loop2, loop1)
        if min(a1, a2) >= max_loop or len(big) < 3:
            break
        pts, changed = big, True
    if not changed:
        return xy
    return np.vstack([pts, pts[:1]]).tolist()


def clean_strays(drawing, size=224):
    """Studio cleanup of a generated drawing: small self-intersection loops cut off the fill
    outlines (untangle_fill), then paths that show mostly as stray pieces removed
    (drop_stray_paths). Vector geometry only. Returns (drawing, dict(untangled, removed))."""
    paths, untangled = [], 0
    for p in drawing.paths:
        if p.kind == 'fill':
            xy = untangle_fill(p.xy)
            if xy is not p.xy:
                p = Path(p.kind, xy, p.color, p.width, p.closed, p.depth)
                untangled += 1
        paths.append(p)
    if untangled:
        drawing = LayeredDrawing(paths, dict(drawing.metadata))
    drawing, removed = drop_stray_paths(drawing, size)
    return drawing, dict(untangled=untangled, removed=removed)


def drop_stray_paths(drawing, size=224, tiny_share=TINY_SHARE, rounds=2):
    """Remove the paths that show mostly as stray pieces (isolated paint components below
    `tiny_share` of the canvas): judged on what is visible, so a path that peeks out
    from under another shape as a speck counts by its visible part. Paths whose visible
    paint lies mainly on a larger component (eyes, spots on a body) stay. Generic
    geometry, no subject rules. Returns (drawing, removed count)."""
    from scipy import ndimage
    removed = 0
    for _ in range(rounds):
        paint = np.asarray(render(drawing, size).convert('L'), dtype=np.float32)/255 < .97
        lab, n = ndimage.label(paint)
        if n < 2:
            break
        sizes = ndimage.sum(paint, lab, range(1, n+1))
        stray = np.zeros(n+1, bool)
        stray[1:] = sizes < tiny_share*paint.size
        if not stray.any():
            break
        top = top_path_ids(drawing, size)
        vis = paint & (top >= 0)
        total = np.bincount(top[vis], minlength=len(drawing.paths))
        in_stray = np.bincount(top[vis & stray[lab]], minlength=len(drawing.paths))
        drop = (total > 0) & (in_stray >= .6*total)
        if not drop.any() or drop.all():
            break
        drawing = LayeredDrawing([p for p, d in zip(drawing.paths, drop) if not d], dict(drawing.metadata))
        removed += int(drop.sum())
    return drawing, removed


def hex_color(rgb):
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0, 1)
    return '#'+''.join(f'{int(round(c*255)):02x}' for c in rgb)


def color_rgb(hexstr):
    return np.array([int(hexstr[i:i+2], 16)/255 for i in (1, 3, 5)])
