"""Select-then-frame: fit the chosen drawing to the canvas after the CLIP pick, with no extra model evaluations.

Decoding clips every point to the canvas, which flattens the edge of a subject drawn too large or off-centre. When the
chosen drawing's unclipped outline runs clearly off the canvas (its 0.3-99.7% point quantiles leave [0, 1]), its live
path tokens get one uniform scale (no smaller than 0.80, 2% margin) and one shift, before the decode clips anything.
Line widths scale with the drawing. Generic geometry: nothing here depends on the prompt or the subject.
"""
import numpy as np

from .models.layered_codec import CLOSED, CX, CY, EXIST, KIND, SCALE, WIDTH


def unclipped_points(codec, z):
    """Outline points [K, samples, 2] of token rows z [K, dim] in canvas units, before decode clipping."""
    raw = z.astype(np.float64)*codec.std + codec.mean
    xy = codec.shape_points(raw, (raw[:, KIND] >= 0) | (raw[:, CLOSED] >= 0))
    return xy * np.exp(raw[:, None, SCALE, None].clip(-9, .7)) + (raw[:, None, CX:CY+1]+1)/2


def fit_live_tokens(codec, z, pad=.02, floor=.80):
    """Bounded similarity transform of live tokens; returns (tokens, scale, [dx, dy])."""
    xy = unclipped_points(codec, z).reshape(-1, 2)
    if xy.min() >= 0 and xy.max() <= 1:
        return z, 1., [0., 0.]
    lo, hi = np.quantile(xy, [.003, .997], axis=0)
    # do not shrink the whole drawing for an isolated outlier
    if lo.min() >= 0 and hi.max() <= 1:
        return z, 1., [0., 0.]
    scale = float(np.clip((1-2*pad)/max((hi-lo).max(), 1e-6), floor, 1.))
    low, high = pad-lo*scale, 1-pad-hi*scale
    delta = np.where(low <= high, np.minimum(np.maximum((1-scale)/2, low), high), (low+high)/2)
    out = z.copy()
    raw = z.astype(np.float64)*codec.std + codec.mean
    raw[:, CX:CY+1] = (raw[:, CX:CY+1]+1)*scale+2*delta-1
    raw[:, [SCALE, WIDTH]] += np.log(scale)
    out[:, CX:WIDTH+1] = ((raw-codec.mean)/codec.std)[:, CX:WIDTH+1]
    return out, scale, delta.tolist()


def fit_selected(codec, z):
    """Tokens z [capacity, dim] with the padding rows untouched, and the transform in canvas units."""
    live = z[:, EXIST] >= 0
    if not live.any():
        raise ValueError('No active paths to frame')
    transformed, scale, delta = fit_live_tokens(codec, z[live])
    fitted = z.copy()
    fitted[live] = transformed
    return fitted, dict(scale=scale, translation=delta, applied=bool(scale != 1 or any(delta)))
