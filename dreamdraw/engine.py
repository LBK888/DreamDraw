"""Text-to-vector generation with the released DreamDraw LayeredFlow model.

prompt -> CLIP ViT-B/32 text features -> path count N from the learned count prior
-> seeded noise in path-token space -> flow ODE with classifier-free guidance -> path
tokens -> codec decode -> fills + strokes -> SVG.

Several candidates are drawn per prompt; they are ranked by the CLIP similarity of
their own vector rendering (scoring only). If the chosen drawing runs off the canvas,
it is scaled and shifted to fit (framing.py), and it then loses its stray pieces
(isolated specks). Both steps are generic geometry. No raster generator, no tracing,
no subject templates and no colour keywords are used at generation time.
"""
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from .framing import fit_selected
from .geometry.layered import BROKEN_PIECES, DISPLAY_OUTLINE, clean_strays, paint_fragments, render, to_svg
from .models.clip_text import load_clip, text_features
from .models.count_prior import CountPrior
from .models.layered_codec import LayeredCodec
from .models.layered_flow import LayeredFlow
from .repro import seed_for, sha256

FORMAT = 'dreamdraw-release/1'
FILES = ('model.safetensors', 'count_prior.safetensors', 'codec.npz')


def pick_candidate(scores, stray, fragment_filter=False):
    """Index of the chosen candidate. scores: {i: CLIP similarity}; stray: {i: stray pieces}.
    With the filter, candidates with >= BROKEN_PIECES stray pieces are passed over (off by
    default: in our tests the CLIP choice was recognised more often)."""
    if not fragment_filter:
        return max(scores, key=scores.get)
    whole = [i for i in scores if stray[i] < BROKEN_PIECES]
    if whole:
        return max(whole, key=scores.get)
    return min(scores, key=lambda i: (stray[i], -scores[i]))


def default_threads():
    return max(1, min(8, os.cpu_count() or 1))


class DreamDraw:
    """Loads a model folder (config.json, model.safetensors, count_prior.safetensors, codec.npz)."""

    def __init__(self, model_dir, *, device='cpu', threads=None, verify=True, fit_frame=None):
        """fit_frame: None = the model's setting (config.json sampler.fit_frame), or True / False."""
        start = time.perf_counter()
        self.model_dir = Path(model_dir)
        config = json.loads((self.model_dir/'config.json').read_text(encoding='utf-8'))
        if config.get('format') != FORMAT:
            raise ValueError(f'{self.model_dir} is not a DreamDraw release folder ({FORMAT})')
        if verify:
            for name in FILES:
                if sha256(self.model_dir/name) != config['files'][name]:
                    raise ValueError(f'Checksum mismatch for {name}; download the model again')
        self.config, self.name = config, config['name']
        self.threads = threads or default_threads()
        torch.set_num_threads(self.threads)
        codec = config['codec']
        self.codec = LayeredCodec.load(self.model_dir/'codec.npz')
        self.capacity, self.styles = codec['capacity'], codec['styles']
        self.fill_outline = DISPLAY_OUTLINE if codec.get('fill_outline') else False
        # smaller than the training data's ~1st percentile fill area / stroke length
        self.cleanup = dict(min_area=6e-5, min_length=.015)
        self.model = LayeredFlow(**config['model'])
        self.model.load_state_dict(load_file(self.model_dir/'model.safetensors'))
        self.model.eval().to(device)
        self.device = device
        self.levels = config['model'].get('levels', 0)
        self.prior = CountPrior(**config['count_prior'])
        self.prior.load_state_dict(load_file(self.model_dir/'count_prior.safetensors'))
        self.prior.eval()
        self.clip, self.preprocess, self.tokenizer = load_clip()
        self.null = text_features(self.clip, self.tokenizer, [''])
        sampler = config['sampler']
        self.candidates, self.cfg, self.default_steps = sampler['candidates'], sampler['cfg'], sampler['steps']
        self.style = sampler.get('style')
        self.fragment_filter = bool(sampler.get('fragment_filter', False))
        self.stray_cleanup = bool(sampler.get('stray_cleanup', True))
        self.fit_frame = bool(sampler.get('fit_frame', False)) if fit_frame is None else bool(fit_frame)
        self.digest = config['files']['model.safetensors']
        self.load_ms = (time.perf_counter()-start)*1000

    @staticmethod
    def caption(prompt):
        """The text the model reads: English prompt, trailing full stop dropped, first letter lower case."""
        text = prompt.strip().rstrip('.').strip()
        return text[0].lower()+text[1:] if text else text

    @torch.inference_mode()
    def generate(self, prompt, seed='1', steps=None, *, cfg=None, candidates=None, level=None, fit_frame=None):
        """level: None = let the text decide; 0 simple, 1 medium, 2 detailed.
        fit_frame: None = the engine's setting; True / False to frame the chosen drawing or not.
        Returns (drawing, svg, timing)."""
        fit_frame = self.fit_frame if fit_frame is None else bool(fit_frame)
        if level is not None and (isinstance(level, bool) or not isinstance(level, int) or not 0 <= level < max(1, self.levels)):
            raise ValueError('Detail level must be 0, 1 or 2 (or omitted for automatic)')
        steps = steps or self.default_steps
        if isinstance(steps, bool) or not isinstance(steps, int) or not 4 <= steps <= 200:
            raise ValueError('Steps must be an integer within 4..200')
        k = candidates or self.candidates
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 16:
            raise ValueError('Candidates must be an integer within 1..16')
        cfg = self.cfg if cfg is None else float(cfg)
        torch.set_num_threads(self.threads)
        t0 = time.perf_counter()
        caption = self.caption(prompt)
        if not caption:
            raise ValueError('Empty prompt')
        pooled, tokens, mask = text_features(self.clip, self.tokenizer, [caption])
        style = self.style
        st = torch.tensor([len(self.styles) if style is None else self.styles.index(style)])
        dev = self.device
        cond = (pooled.expand(k, -1).to(dev), tokens.expand(k, -1, -1).to(dev), mask.expand(k, -1).to(dev), st.expand(k).to(dev))
        null = tuple(x.to(dev) for x in (*self.null, torch.tensor([len(self.styles)])))
        seeds = [seed_for(f'{seed}::{i}', 'layered-v1') for i in range(k)]
        noise = torch.stack([torch.randn(self.capacity, self.codec.dim, generator=torch.Generator().manual_seed(s)) for s in seeds])
        # path budget N per candidate from the count prior; only the N alive tokens are computed
        plv = torch.full((k,), self.levels if level is None else level)
        counts = self.prior.sample(pooled.expand(k, -1), mask.expand(k, -1), st.expand(k), plv, seeds)
        noise = noise[:, :max(counts)]
        alive = (torch.arange(noise.shape[1])[None] < torch.tensor(counts)[:, None]).to(dev)
        noise = noise.to(dev)
        t1 = time.perf_counter()
        lv = None if level is None or not self.levels else torch.full((k,), level, device=dev)
        z = self.model.sample(noise, *cond, null=null, steps=steps, cfg=cfg, heun=False, level=lv,
                              alive=alive, loops=1, loop_from=0.).float().cpu()
        t2 = time.perf_counter()
        drawings = []
        for zi in z.numpy():
            try:
                drawings.append(self.codec.decode(zi, dict(fill_outline=self.fill_outline), **self.cleanup))
            except ValueError:
                drawings.append(None)
        live = [i for i, d in enumerate(drawings) if d is not None]
        if not live:
            raise ValueError('The model produced no paths for this seed; try another seed')
        scores, stray = {}, {}
        if len(live) > 1:
            renders = {i: render(drawings[i], 224) for i in live}
            images = torch.stack([self.preprocess(renders[i]) for i in live])
            feats = torch.nn.functional.normalize(self.clip.encode_image(images), dim=-1)
            text = torch.nn.functional.normalize(self.clip.encode_text(self.tokenizer([caption])), dim=-1)
            for i, s in zip(live, (feats@text.T)[:, 0].tolist()):
                scores[i] = s
                stray[i] = paint_fragments(renders[i])['stray']
            chosen = pick_candidate(scores, stray, self.fragment_filter)
        else:
            chosen = live[0]
        t3 = time.perf_counter()
        drawing = drawings[chosen]
        framing = None
        if fit_frame:
            selected, framing = fit_selected(self.codec, z[chosen].numpy())
            if framing['applied']:
                drawing = self.codec.decode(selected, dict(fill_outline=self.fill_outline), **self.cleanup)
        cleaned = dict(untangled=0, removed=0)
        if self.stray_cleanup:
            drawing, cleaned = clean_strays(drawing)
        drawing.metadata.update(
            prompt=prompt, model_prompt=caption, seed=str(seed), model=self.name, model_sha256=self.digest,
            native_vector_generation=True, raster_generation=False, denoising_steps=steps, cfg=cfg, candidates=k,
            selected_candidate=chosen, detail_level='auto' if level is None else f'L{level}',
            path_budget=counts[chosen], candidate_budgets=counts,
            candidate_scores={str(i): s for i, s in scores.items()},
            fit_frame=fit_frame, **(dict(post_selection_frame=framing) if framing else {}),
            stray_cleanup=self.stray_cleanup, stray_paths_removed=cleaned['removed'], fills_untangled=cleaned['untangled'])
        svg = to_svg(drawing)
        t4 = time.perf_counter()
        timing = dict(model_load_ms=self.load_ms, text_ms=(t1-t0)*1000, sampling_ms=(t2-t1)*1000,
                      ranking_ms=(t3-t2)*1000, export_ms=(t4-t3)*1000, pipeline_ms=(t4-t0)*1000)
        return drawing, svg, timing
