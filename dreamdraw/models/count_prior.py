"""Learned path budget p(N | text, style, detail level) for count-conditioned flows.

Variable-size set generation in the EDM manner: the number of paths is drawn
first from a small conditional prior, then the flow generates exactly that many
path tokens. The prior sees only the CLIP text features (pooled + prompt
length), the style id and the detail level, so the budget follows the prompt
('a doodle of a cat' small, a long dream sentence large) without any keyword
rules. Categorical over log-spaced count bins (multi-modal: a bare noun can be
drawn at any level).
"""
import math
import numpy as np
import torch
from torch import nn


def count_edges(capacity):
    """Integer bin edges: unit bins for small counts, log-spaced above."""
    edges = sorted(set(int(round(x)) for x in np.geomspace(1, capacity+1, 48)))
    return torch.tensor(edges)


class CountPrior(nn.Module):
    def __init__(self, capacity, text_dim=512, styles=10, levels=3, hidden=512, dropout=.1):
        super().__init__()
        self.config = dict(capacity=capacity, text_dim=text_dim, styles=styles, levels=levels, hidden=hidden, dropout=dropout)
        self.register_buffer('edges', count_edges(capacity))
        self.style = nn.Embedding(styles+1, 64)     # index `styles` = any
        self.level = nn.Embedding(levels+1, 64)     # index `levels` = let the text decide
        self.net = nn.Sequential(nn.Linear(text_dim+1+128, hidden), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, len(self.edges)-1))

    def forward(self, pooled, token_mask, style, level):
        length = token_mask.float().sum(-1, keepdim=True)/64.
        return self.net(torch.cat([pooled.float(), length, self.style(style), self.level(level)], -1))

    def bin_of(self, n):
        return (torch.bucketize(n, self.edges, right=True)-1).clamp(0, len(self.edges)-2)

    @torch.no_grad()
    def sample(self, pooled, token_mask, style, level, seeds, temperature=1.):
        """One count per row, reproducible per seed: bin from the categorical,
        then uniform within the bin."""
        logits = self.forward(pooled, token_mask, style, level).float().cpu()/temperature
        p = torch.softmax(logits, -1)
        out = []
        for row, s in zip(p, seeds):
            g = torch.Generator().manual_seed(int(s) % (2**63))
            b = int(torch.multinomial(row, 1, generator=g))
            lo, hi = int(self.edges[b]), int(self.edges[b+1])
            out.append(lo+int(torch.randint(0, max(1, hi-lo), (1,), generator=g)))
        return [max(1, min(n, self.config['capacity'])) for n in out]

    def save(self, path):
        torch.save(dict(config=self.config, state=self.state_dict()), path)

    @classmethod
    def load(cls, path, device='cpu'):
        d = torch.load(path, map_location=device, weights_only=False)
        m = cls(**d['config'])
        m.load_state_dict(d['state'])
        return m.eval().to(device)
