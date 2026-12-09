"""Permutation-equivariant flow-matching transformer over layered path tokens.

Native vector generation: seed noise in token space -> velocity field -> tokens
-> fills/strokes -> SVG. Text enters through AdaLN (pooled CLIP text embedding
+ style + time) and cross-attention over CLIP text token features, so
attributes can bind to parts instead of collapsing into one pooled vector.
No positional embedding over path slots: the set has no intrinsic order.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, hidden, heads, mlp=4., dropout=0.):
        super().__init__()
        self.heads = heads
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden, hidden*3)
        self.proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.q = nn.Linear(hidden, hidden)
        self.kv = nn.Linear(hidden, hidden*2)
        self.cproj = nn.Linear(hidden, hidden)
        self.norm3 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(hidden, int(hidden*mlp)), nn.GELU(approximate='tanh'), nn.Linear(int(hidden*mlp), hidden))
        self.table = nn.Parameter(torch.randn(9, hidden)/hidden**.5)   # adaLN-single offsets

    def split(self, x):
        b, n, d = x.shape
        return x.view(b, n, self.heads, d//self.heads).transpose(1, 2)

    def forward(self, x, mod, text, text_mask, key_mask=None):
        s1, c1, g1, s2, c2, g2, s3, c3, g3 = (mod+self.table[None]).unbind(1)
        h = self.norm1(x)*(1+c1[:, None])+s1[:, None]
        q, k, v = self.qkv(h).chunk(3, -1)
        a = F.scaled_dot_product_attention(self.split(q), self.split(k), self.split(v), attn_mask=key_mask)
        x = x+g1[:, None]*self.drop(self.proj(a.transpose(1, 2).flatten(2)))
        h = self.norm2(x)*(1+c2[:, None])+s2[:, None]
        k, v = self.kv(text).chunk(2, -1)
        a = F.scaled_dot_product_attention(self.split(self.q(h)), self.split(k), self.split(v), attn_mask=text_mask)
        x = x+g2[:, None]*self.drop(self.cproj(a.transpose(1, 2).flatten(2)))
        h = self.norm3(x)*(1+c3[:, None])+s3[:, None]
        return x+g3[:, None]*self.drop(self.ff(h))


class TextBlock(nn.Module):
    """Two-way self-attention over the prompt tokens (text refiner): a causal language model's early tokens have not read
    the rest of the prompt. Zero-initialized outputs: it starts as the identity."""

    def __init__(self, hidden, heads, mlp=4., dropout=0.):
        super().__init__()
        self.heads = heads
        self.drop = nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.qkv, self.proj = nn.Linear(hidden, hidden*3), nn.Linear(hidden, hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, int(hidden*mlp)), nn.GELU(approximate='tanh'), nn.Linear(int(hidden*mlp), hidden))
        for lin in (self.proj, self.ff[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = (a.view(b, n, self.heads, d//self.heads).transpose(1, 2) for a in self.qkv(self.norm1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x+self.drop(self.proj(a.transpose(1, 2).flatten(2)))
        return x+self.drop(self.ff(self.norm2(x)))


class LayeredFlow(nn.Module):
    def __init__(self, dim, hidden=384, layers=10, heads=6, text_dim=512, text_width=512, styles=8, dropout=0., levels=0,
                 budget=False, selfcond=False, staged=False, loop=None, refiner=0, clip_tokens=0):
        super().__init__()
        self.config = dict(dim=dim, hidden=hidden, layers=layers, heads=heads, text_dim=text_dim,
                           text_width=text_width, styles=styles, dropout=dropout, levels=levels, budget=budget, selfcond=selfcond,
                           **(dict(staged=True) if staged else {}), **(dict(loop=dict(loop)) if loop else {}),
                           **(dict(refiner=refiner) if refiner else {}), **(dict(clip_tokens=clip_tokens) if clip_tokens else {}))
        # Looped core (a trial that was not adopted; the released model is unlooped): blocks[start:end] can be visited up to `max` times in
        # one evaluation, with the same weights (more depth, no more parameters). Each extra visit adds its own adaLN
        # offset (a loop-index embedding) and moves the state only through its own per-channel gate:
        # h <- h + gate * (core(h) - h). Both start at zero, so every loop count first computes exactly the unlooped
        # model (an unlooped checkpoint loads unchanged) and training opens the gates.
        self.loop = dict(loop) if loop else None
        if loop:
            s, e, m = int(loop['start']), int(loop['end']), int(loop['max'])
            if not (0 <= s < e <= layers and m >= 2):
                raise ValueError('loop needs 0 <= start < end <= layers and max >= 2')
            self.loop_mod = nn.Parameter(torch.zeros(m-1, 9, hidden))
            self.loop_gate = nn.Parameter(torch.zeros(m-1, hidden))
        self.inp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.time = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.pooled = nn.Sequential(nn.Linear(text_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.style = nn.Embedding(styles+1, hidden)          # index `styles` = unconditional
        # Detail level (index `levels` = let the text decide); zero-init so an
        # older checkpoint without levels starts out unchanged.
        self.levels = levels
        if levels:
            self.level = nn.Embedding(levels+1, hidden)
            nn.init.zeros_(self.level.weight)
        # Count-conditioned mode: the number of paths N is given (drawn from a
        # learned prior), only the N alive tokens attend to each other, and N
        # enters the conditioning. Zero-init, so a plain checkpoint starts unchanged.
        self.counted = budget
        if budget:
            self.count = nn.Sequential(nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            nn.init.zeros_(self.count[2].weight)
            nn.init.zeros_(self.count[2].bias)
        # Self-conditioning: the model also reads its own previous estimate of the clean tokens,
        # so late steps refine a coherent drawing instead of a noisy one. Zero-init: a checkpoint
        # trained without it starts out unchanged; no previous estimate = zeros.
        self.selfcond = selfcond
        if selfcond:
            self.prev = nn.Linear(dim, hidden, bias=False)
            nn.init.zeros_(self.prev.weight)
        # Staged generation (an experimental probe, unused by the released model): some
        # path tokens can be given clean (`known`: the large fills drawn first) and a drawing can be
        # asked for as its base only (`stage` 1). Zero-init: an older checkpoint starts unchanged.
        self.staged = staged
        if staged:
            self.known = nn.Parameter(torch.zeros(hidden))
            self.stage = nn.Embedding(2, hidden)
            nn.init.zeros_(self.stage.weight)
        # tokens of text_width: CLIP's (512) or a language model's (not in this release); `refiner` two-way blocks on
        # top of the projection, for causal language-model features
        # clip_tokens=K: both; the first K tokens are CLIP's (in the first text_dim channels), the rest the language
        # model's. `text` then stays CLIP's projection (an older checkpoint loads unchanged) and `text2` reads the others.
        self.clip_tokens, self.text_dim = clip_tokens, text_dim
        width = text_dim if clip_tokens else text_width
        self.text = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        if clip_tokens:
            self.text2 = nn.Sequential(nn.LayerNorm(text_width), nn.Linear(text_width, hidden))
        if refiner:
            self.refine = nn.ModuleList([TextBlock(hidden, heads, dropout=dropout) for _ in range(refiner)])
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 9*hidden))
        self.blocks = nn.ModuleList([Block(hidden, heads, dropout=dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Linear(hidden, 2*hidden)
        self.out = nn.Linear(hidden, dim)
        for b in self.blocks:
            for lin in (b.proj, b.cproj, b.ff[2]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer('freq', torch.exp(-math.log(10000)*torch.arange(128)/128), persistent=False)
        self.register_buffer('cfreq', torch.arange(1, 17)*math.pi/2, persistent=False)

    def embed_t(self, t):
        a = t[:, None]*1000*self.freq[None]
        return self.time(torch.cat([a.sin(), a.cos()], -1))

    def forward(self, z, t, pooled, tokens, token_mask, style, level=None, alive=None, prev=None, known=None, stage=None,
                loops=None, readouts=False):
        """z [B,N,dim]; t [B]; pooled [B,text_dim]; tokens [B,L,text_width];
        token_mask [B,L] bool (True = attend); style [B] long; level [B] long or None;
        alive [B,N] bool (count-conditioned models: the path tokens to generate);
        prev [B,N,dim] (self-conditioned models: the previous clean estimate, None = none yet);
        known [B,N] bool, stage [B] long (staged models: tokens given clean in z; 1 = base-only drawing);
        loops (looped models): visits of the looped core, 1..max (None = 1); readouts: return the velocity after
        every visit (a list; the last one is the `loops` answer) for deep supervision."""
        c = self.embed_t(t)+self.pooled(pooled)+self.style(style)
        if getattr(self, 'staged', False) and stage is not None:
            c = c+self.stage(stage)
        if self.levels:
            if level is None:
                level = torch.full_like(style, self.levels)
            c = c+self.level(level)
        key_mask = None
        if self.counted:
            if alive is None:
                raise ValueError('Count-conditioned flow needs the alive-token mask')
            a = (alive.float().sum(1).clamp(min=1).log()/math.log(256))[:, None]*self.cfreq[None]
            c = c+self.count(torch.cat([a.sin(), a.cos()], -1))
            key_mask = alive[:, None, None, :]
        mod = self.mod(c).view(len(z), 9, -1)
        k = getattr(self, 'clip_tokens', 0)
        if k:
            text = torch.cat([self.text(tokens[:, :k, :self.text_dim]), self.text2(tokens[:, k:])], 1)
        else:
            text = self.text(tokens)
        mask = token_mask[:, None, None, :]
        for b in getattr(self, 'refine', ()):
            text = b(text, mask)
        h = self.inp(z)
        if prev is not None and getattr(self, 'selfcond', False):
            h = h+self.prev(prev)
        if known is not None and getattr(self, 'staged', False):
            h = h+known[..., None].to(h.dtype)*self.known

        def run(blocks, h, m):
            for b in blocks:
                if getattr(self, 'grad_ckpt', False) and self.training and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    h = checkpoint(b, h, m, text, mask, key_mask, use_reentrant=False)
                else:
                    h = b(h, m, text, mask, key_mask)
            return h

        shift, scale = self.final_mod(F.silu(c)).chunk(2, -1)

        def head(h):
            return self.out(self.final_norm(h)*(1+scale[:, None])+shift[:, None])

        lp = getattr(self, 'loop', None)
        if not lp:
            if loops not in (None, 1) or readouts:
                raise ValueError('This flow has no looped core')
            return head(run(self.blocks, h, mod))
        s, e, R = lp['start'], lp['end'], 1 if loops is None else int(loops)
        if not 1 <= R <= lp['max']:
            raise ValueError(f"loops must be within 1..{lp['max']}")
        h = run(self.blocks[:s], h, mod)
        outs = []
        for r in range(R):
            if r == 0:
                h = run(self.blocks[s:e], h, mod)
            else:
                h = h+self.loop_gate[r-1].to(h.dtype)*(run(self.blocks[s:e], h, mod+self.loop_mod[r-1][None])-h)
            if readouts or r == R-1:
                outs.append(head(run(self.blocks[e:], h, mod)))
        return outs if readouts else outs[-1]

    @torch.inference_mode()
    def sample(self, noise, pooled, tokens, token_mask, style, null, steps=40, cfg=3., schedule='cosine', heun=False,
               level=None, alive=None, loops=1, loop_from=0.):
        """Euler ODE from noise (t=0) to data (t=1). `null` = (pooled, tokens, mask, style)
        for the unconditional branch; cfg <= 1 skips it. `alive` [B,N] bool: the
        given path tokens of a count-conditioned model (existence is not sampled).
        loops, loop_from (looped models): visits of the looped core at the steps with t >= loop_from
        (one visit before), e.g. 3 from 0.8: extra depth only late in the flow, where fragments are made."""
        z = noise
        if alive is not None:
            exist = torch.where(alive, 1., -1.).to(z.dtype)
            z = z.clone()
            z[..., 0] = exist
        n = len(z)
        if schedule == 'cosine':   # denser steps near data, where fine geometry is resolved
            ts = (1-torch.cos(torch.linspace(0, math.pi/2, steps+1)))
            ts = ts/ts[-1]
        else:
            ts = torch.linspace(0, 1, steps+1)
        ts = ts.to(z.device)
        guided = cfg > 1
        if guided:
            P = torch.cat([pooled, null[0].expand(n, -1)])
            L = max(tokens.shape[1], null[1].shape[1])
            pad = lambda x, m: (F.pad(x, (0, 0, 0, L-x.shape[1])), F.pad(m, (0, L-m.shape[1]), value=False))
            tk, mk = pad(tokens, token_mask)
            ntk, nmk = pad(null[1].expand(n, -1, -1), null[2].expand(n, -1))
            T, M = torch.cat([tk, ntk]), torch.cat([mk, nmk])
            S = torch.cat([style, null[3].expand(n)])
            Lv = None if level is None else torch.cat([level, level])
            Al = None if alive is None else torch.cat([alive, alive])
        prev = [None]       # self-conditioned models: the clean estimate of the last evaluation
        def velocity(x, t):
            tt = t.expand(n)
            R = int(loops) if float(t) >= loop_from else 1
            kw = dict(loops=R) if R > 1 else {}
            if guided:
                pv = None if prev[0] is None else torch.cat([prev[0], prev[0]])
                vc, vu = self(torch.cat([x, x]), torch.cat([tt, tt]), P, T, M, S, Lv, Al, pv, **kw).chunk(2)
                v = vu+cfg*(vc-vu)
            else:
                v = self(x, tt, pooled, tokens, token_mask, style, level, alive, prev[0], **kw)
            if getattr(self, 'selfcond', False):
                prev[0] = clean_estimate(x, v, t, exist if alive is not None else None)
            return v
        for i in range(steps):
            t0, t1 = ts[i], ts[i+1]
            v = velocity(z, t0)
            if heun and i < steps-1:
                v = .5*(v+velocity(z+(t1-t0)*v, t1))
            z = z+(t1-t0)*v
            if alive is not None:
                z[..., 0] = exist
        return z


def clean_estimate(x, v, t, exist=None):
    """The clean tokens a velocity points at from x at time t (t scalar or [B]); existence given
    for count-conditioned models. Same form in training and sampling."""
    t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
    est = x+(1-t.reshape(-1, 1, 1))*v.to(x.dtype)
    if exist is not None:
        est = est.clone()
        est[..., 0] = exist
    return est


def load_flow_state(model, state):
    """Load weights; a self-conditioned model may start from a checkpoint without that input
    (its zero-initialized layer is the only thing allowed to be missing)."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(('prev.', 'known', 'stage.', 'loop_')) for k in missing):
        raise ValueError(f'Checkpoint does not fit the model: missing {missing}, unexpected {unexpected}')
    return model


TEXT_KEYS = ('text.', 'text2.', 'refine.')


def swap_text_state(model, state):
    """Load a checkpoint trained with another text side: every weight but the text layers that changed (projection,
    refiner), which keep their fresh values. CLIP's projection is kept when the model still reads CLIP tokens (a refiner
    or a second encoder added on top of it). Returns the names that were not loaded."""
    own = model.state_dict()
    clip_before = not any(k.startswith('text2.') for k in state) and all(
        k in own and own[k].shape == v.shape for k, v in state.items() if k.startswith('text.'))
    clip_now = model.clip_tokens or model.config['text_width'] == model.text_dim
    fresh = tuple(k for k in TEXT_KEYS if not (k == 'text.' and clip_before and clip_now))
    keep = {k: v for k, v in state.items() if not k.startswith(fresh)}
    missing = [k for k in own if k not in keep]
    if any(not k.startswith(TEXT_KEYS) for k in missing) or any(k not in own or own[k].shape != v.shape for k, v in keep.items()):
        raise ValueError('Only the text layers may differ when the text encoder is swapped')
    model.load_state_dict({**own, **keep})
    return missing


def expand_state(state, old_dim, new_dim, model, index=None):
    """Load weights trained with `old_dim` token dims into a wider model: new
    input columns and output rows start at zero (and any new embedding).
    index: the new position of each old dim (LayeredCodec.token_map; default: the
    first old_dim positions, i.e. new dims appended)."""
    index = list(range(old_dim)) if index is None else list(index)
    if len(index) != old_dim or max(index) >= new_dim:
        raise ValueError('index must give a new position for every old token dim')
    own = model.state_dict()
    for k, v in state.items():
        # index assignment needs both sides on one device: the state may come from a CPU file
        # (Colab v13b init) while the model is already on the GPU
        if k == 'inp.0.weight' and v.shape[1] == old_dim:
            w = torch.zeros_like(own[k])
            w[:, index] = v.to(w)
            v = w
        elif k in ('out.weight', 'out.bias') and v.shape[0] == old_dim:
            w = torch.zeros_like(own[k])
            w[index] = v.to(w)
            v = w
        elif k == 'style.weight' and v.shape[0] < own[k].shape[0]:
            # styles appended: old ids keep their rows, the unconditional row moves
            # to the end, and each new style starts as 'unconditional'
            w = own[k].clone()
            old = v.shape[0]-1
            w[:old] = v[:old]
            w[old:] = v[-1]
            v = w
        own[k] = v
    model.load_state_dict(own)
    return model


def expand_depth(state, model):
    """Function-preserving deepening (progressive growing): old block i becomes
    block 2i of the deeper model; every inserted block keeps its zero-initialized
    output projections (proj, cproj, ff[2]) and so starts as an identity residual.
    The deeper model computes exactly what the old one did, then trains on."""
    own = model.state_dict()
    old_layers = 1+max(int(k.split('.')[1]) for k in state if k.startswith('blocks.'))
    new_layers = len(model.blocks)
    if new_layers % old_layers:
        raise ValueError('New depth must be a multiple of the old depth')
    step = new_layers//old_layers
    for k, v in state.items():
        if k.startswith('blocks.'):
            i = int(k.split('.')[1])
            own[k.replace(f'blocks.{i}.', f'blocks.{i*step}.', 1)] = v
        elif k in own and own[k].shape == v.shape:
            own[k] = v
    model.load_state_dict(own)
    return model
