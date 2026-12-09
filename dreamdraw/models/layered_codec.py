"""Token codec for layered colour paths (one token = one fill region or one pen stroke).

Geometry is a canonical arc-length polyline in a local frame, projected onto
PCA bases fitted on the training split only (separate bases for closed and
open paths). Not a neural VAE. No object taxonomy anywhere in the token.

Token layout (dims):
  0 exist (+1 / -1)   1 kind (fill +1 / stroke -1)   2 closed (+1 / -1)
  3-4 centre (2c-1)   5 log scale   6 log width   7-9 RGB (2c-1)   10.. shape coefficients
  last (depth codecs only): coarse depth layer -1 / 0 / +1
"""
import math
import numpy as np
from ..geometry.layered import LayeredDrawing, Path, color_rgb, hex_color, polygon_area

EXIST, KIND, CLOSED, CX, CY, SCALE, WIDTH, R, G, B, SHAPE = range(11)


def resample(xy, n, closed):
    xy = np.asarray(xy, dtype=np.float64)
    if closed and np.linalg.norm(xy[0]-xy[-1]) > 1e-9:
        xy = np.vstack([xy, xy[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if d[-1] <= 0:
        return np.repeat(xy[:1], n, 0)
    t = np.linspace(0, d[-1], n+1 if closed else n)
    out = np.column_stack([np.interp(t, d, xy[:, j]) for j in (0, 1)])
    return out[:-1] if closed else out


def canonical(xy, closed, n):
    """Arc-length samples with a deterministic start/direction convention.

    Closed: counter-clockwise (in y-down canvas coordinates: positive shoelace),
    starting at the sample whose direction from the centroid is straight up.
    Open: starts at the end with smaller x (ties: smaller y).
    """
    p = resample(xy, n, closed)
    if closed:
        area2 = np.sum(p[:, 0]*np.roll(p[:, 1], -1)-p[:, 1]*np.roll(p[:, 0], -1))
        if area2 < 0:
            p = p[::-1]
        c = p.mean(0)
        ang = np.arctan2(p[:, 0]-c[0], -(p[:, 1]-c[1]))      # 0 = straight up
        p = np.roll(p, -int(np.argmin(np.abs(ang))), axis=0)
    elif (p[-1, 0], p[-1, 1]) < (p[0, 0], p[0, 1]):
        p = p[::-1]
    return p


def frame(p):
    lo, hi = p.min(0), p.max(0)
    center = (lo+hi)/2
    scale = max(float((hi-lo).max()), 1e-4)
    return center, scale, (p-center)/scale


class LayeredCodec:
    def __init__(self, samples, rank, bases, norm, depth=False):
        self.samples, self.rank, self.depth = int(samples), int(rank), bool(depth)
        self.bases = {k: (np.asarray(v[0], np.float32), np.asarray(v[1], np.float32), np.asarray(v[2], np.float32))
                      for k, v in bases.items()}           # kind -> (mean, basis[rank,2n], std[rank])
        self.mean, self.std = (np.asarray(x, np.float32) for x in norm)   # per-dim token normalization
        self.dim = SHAPE+self.rank+(1 if self.depth else 0)

    def with_depth(self):
        """Same bases plus a depth dimension (raw -1/0/+1, unit-normalized)."""
        if self.depth:
            return self
        return LayeredCodec(self.samples, self.rank, self.bases,
                            (np.r_[self.mean, 0.], np.r_[self.std, 1.]), depth=True)

    def extend(self, drawings, rank):
        """The same codec with `rank` shape modes instead of self.rank.

        The first self.rank modes, their normalization and every other token dim are
        kept exactly; the new modes are the top principal components of what this codec
        leaves unexplained on `drawings` (orthogonal to the old modes), normalized like
        fit() does. A token of the old codec is therefore a prefix of the new token
        (shape dims SHAPE..SHAPE+self.rank, depth stays the last dim) and decodes the
        same with the new dims at zero, so a trained flow can be widened instead of
        retrained. Reason: 40 modes melt large outlines (hydrant arms, roof
        eaves); 64 modes cut Z-Image L0 codec failures from 38% to 8%."""
        if rank <= self.rank:
            raise ValueError('extend() needs more modes than the codec has')
        rows = self.local_rows(drawings, self.samples)
        bases, extra_std = {}, {}
        for key in ('closed', 'open'):
            mean, basis, std = (np.asarray(x, np.float64) for x in self.bases[key])
            X = np.stack([r['local'] for r in rows if r['closed'] == (key == 'closed')])-mean
            R = X-(X@basis.T)@basis
            eig, vec = np.linalg.eigh(R.T@R/max(len(R)-1, 1))
            order = np.argsort(eig)[::-1][:rank-self.rank]
            extra_std[key] = np.sqrt(np.maximum(eig[order], 1e-10))
            bases[key] = (mean, np.vstack([basis, vec[:, order].T]), np.r_[std, extra_std[key]])
        s0 = np.sqrt(float(self.bases['closed'][2][0])*float(self.bases['open'][2][0]))
        new_std = np.sqrt(s0/np.sqrt(np.maximum(extra_std['closed']*extra_std['open'], 1e-20)))
        head = SHAPE+self.rank
        tail = (self.mean[head:], self.std[head:])          # depth dim, if any
        norm = (np.r_[self.mean[:head], np.zeros(rank-self.rank), tail[0]],
                np.r_[self.std[:head], new_std, tail[1]])
        return LayeredCodec(self.samples, rank, bases, norm, depth=self.depth)

    def token_map(self, wider):
        """Where each token dim of this codec sits in `wider` if wider = self.extend(...)
        (header and old shape dims keep their index, depth stays the last dim), else None."""
        if wider.rank < self.rank or wider.depth != self.depth or wider.samples != self.samples:
            return None
        for key in ('closed', 'open'):
            (m0, b0, s0), (m1, b1, s1) = self.bases[key], wider.bases[key]
            if not (np.array_equal(m0, m1) and np.array_equal(b0, b1[:self.rank]) and np.array_equal(s0, s1[:self.rank])):
                return None
        index = list(range(SHAPE+self.rank))+([wider.dim-1] if self.depth else [])
        if not (np.array_equal(self.mean, wider.mean[index]) and np.array_equal(self.std, wider.std[index])):
            return None
        return index

    # -- fitting -----------------------------------------------------------------
    @staticmethod
    def local_rows(drawings, samples):
        rows = []
        for d in drawings:
            for p in d.paths:
                closed = p.closed
                pts = canonical(p.array(), closed, samples)
                c, s, local = frame(pts)
                rows.append(dict(kind=p.kind, closed=closed, center=c, scale=s, local=local.reshape(-1),
                                 width=p.width, rgb=color_rgb(p.color), depth=getattr(p, 'depth', 0)))
        return rows

    @classmethod
    def fit(cls, drawings, samples=48, rank=32):
        rows = cls.local_rows(drawings, samples)
        bases = {}
        for key in ('closed', 'open'):
            X = np.stack([r['local'] for r in rows if r['closed'] == (key == 'closed')])
            mean = X.mean(0)
            cov = (X-mean).T@(X-mean)/max(len(X)-1, 1)
            eig, vec = np.linalg.eigh(cov)
            order = np.argsort(eig)[::-1][:rank]
            std = np.sqrt(np.maximum(eig[order], 1e-10))
            bases[key] = (mean, vec[:, order].T, std)
        codec = cls(samples, rank, bases, (np.zeros(SHAPE+rank), np.ones(SHAPE+rank)))
        raw = np.stack([codec._raw_token(r) for r in rows])
        mean, std = raw.mean(0), raw.std(0)
        # Flags stay +-1; shape coefficients use partial whitening so coarse modes
        # dominate (normalized std = sqrt(std_i/std_0)), fine modes stay small.
        mean[[EXIST, KIND, CLOSED]] = 0
        std[[EXIST, KIND, CLOSED]] = 1
        s0 = np.sqrt(bases['closed'][2][0]*bases['open'][2][0])
        mean[SHAPE:SHAPE+rank] = 0
        std[SHAPE:SHAPE+rank] = np.sqrt(s0/np.sqrt(np.maximum(bases['closed'][2]*bases['open'][2], 1e-20)))
        codec.mean, codec.std = mean.astype(np.float32), std.astype(np.float32)
        return codec

    def _raw_token(self, r):
        t = np.zeros(self.dim, np.float64)
        t[EXIST] = 1
        t[KIND] = 1 if r['kind'] == 'fill' else -1
        t[CLOSED] = 1 if r['closed'] else -1
        t[CX:CY+1] = r['center']*2-1
        t[SCALE] = math.log(r['scale'])
        t[WIDTH] = math.log(max(r['width'], 1e-4))
        t[R:B+1] = r['rgb']*2-1
        mean, basis, std = self.bases['closed' if r['closed'] else 'open']
        t[SHAPE:SHAPE+self.rank] = ((r['local']-mean)@basis.T)/std
        if self.depth:
            t[-1] = r.get('depth', 0)
        return t

    # -- encode / decode ---------------------------------------------------------
    def encode(self, drawing, capacity):
        rows = self.local_rows([drawing], self.samples)
        if len(rows) > capacity:
            raise ValueError('Layered capacity overflow; no paths dropped silently')
        z = np.zeros((capacity, self.dim), np.float32)
        z[:, EXIST] = -1
        # Canonical slot order (fills by area, then strokes by length) is only a
        # storage convention; the flow is permutation-equivariant.
        def key(r):
            area = r['scale']**2
            return (0 if r['kind'] == 'fill' else 1, -area)
        for i, r in enumerate(sorted(rows, key=key)):
            z[i] = (self._raw_token(r)-self.mean)/self.std
        z[len(rows):, 1:] = 0
        return z

    def shape_points(self, raw, closed):
        """Local outlines [K, samples, 2] (unit frame) for raw token rows [K, dim]."""
        out = np.zeros((len(raw), self.samples, 2))
        for key, sel in (('closed', closed), ('open', ~closed)):
            if sel.any():
                mean, basis, std = self.bases[key]
                out[sel] = (mean+(raw[sel, SHAPE:SHAPE+self.rank]*std)@basis).reshape(-1, self.samples, 2)
        return out

    def decode(self, z, metadata=None, exist_threshold=0., min_area=0., min_length=0.):
        """min_area / min_length drop fragments smaller than anything in the
        training data (generic geometric cleanup; 0 disables)."""
        z = np.asarray(z, np.float64)
        z = z[z[:, EXIST] >= exist_threshold]
        raws = z*self.std+self.mean
        closed_all = (raws[:, CLOSED] >= 0) | (raws[:, KIND] >= 0)
        locals_ = self.shape_points(raws, closed_all)
        paths = []
        for raw, closed, local in zip(raws, closed_all, locals_):
            closed = bool(closed)
            kind = 'fill' if raw[KIND] >= 0 else 'stroke'
            scale = math.exp(float(np.clip(raw[SCALE], -9, .7)))
            center = (raw[CX:CY+1]+1)/2
            xy = np.clip(local*scale+center, 0, 1)
            if closed:
                xy = np.vstack([xy, xy[:1]])
            width = float(np.clip(math.exp(raw[WIDTH]), 5e-4, .03))
            color = hex_color((np.clip(raw[R:B+1], -1, 1)+1)/2)
            if kind == 'fill' and polygon_area(xy) < max(2e-6, min_area):
                continue
            if kind == 'stroke' and min_length and np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() < min_length:
                continue
            depth = int(np.clip(np.rint(raw[-1]), -1, 1)) if self.depth else 0
            paths.append(Path(kind, xy.tolist(), color, width, closed, depth))
        if not paths:
            raise ValueError('No active paths decoded')
        return LayeredDrawing(paths, dict(metadata or {})).validate()

    def save(self, path):
        np.savez(path, samples=self.samples, rank=self.rank, mean=self.mean, std=self.std, depth=self.depth,
                 **{f'{k}_{j}': v[i] for k, v in self.bases.items() for i, j in enumerate(('mean', 'basis', 'std'))})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            if 'codec_type' in d.files and str(d['codec_type']) == 'latent':
                raise ValueError('Latent (VAE) codecs are not part of this release')
            bases = {k: (d[f'{k}_mean'], d[f'{k}_basis'], d[f'{k}_std']) for k in ('closed', 'open')}
            depth = bool(d['depth']) if 'depth' in d.files else False
            return cls(int(d['samples']), int(d['rank']), bases, (d['mean'], d['std']), depth=depth)

