# SFID release. Copied from the SFID research repository, eval/ola/core.py @ 3a6af32, and edited minimally.
# Edits: imports point at sfid.third_party; docstrings no longer cite internal notes; removed patch_merger_reference
# (a copy of LocateAnything's patch merger, used only by a test; the release test states the layout directly) and the
# argmax decode_marks (SFID decodes with the posterior mean of sfid/decode.py). Every kept function is unchanged.
"""SFID's address head: geometry, training targets, the read-out head and its loss.

For each requested category and each 14-px square of the model's input image, the head predicts
  - occupancy: is the centre of an object of this category in the square (sigmoid, CenterNet focal loss),
  - count: one or two centres, given occupancy (binary cross-entropy on occupied squares),
  - offsets: where each of the (up to two) centres lies inside the square, x and y in 1-px bins (14-way each).
A square holds at most two centres (capacity 2). The head reads the frozen grounder's 14-px ViT patch features, its
image-token states at a few LLM layers (copied to the four squares of each 28-px token) and the category row's state at
the first-block decision slot. No fallback paths: shape or value errors raise with context.
"""
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .third_party.centernet import _neg_loss, _sigmoid, draw_umich_gaussian, gaussian_radius
from .third_party.sam_transformer import TwoWayTransformer

PATCH, MERGE, LIMIT, CAP, BINS = 14, 28, 6000, 2, 14


# ----------------------------------------------------------------------------------------------------------- geometry
def input_size(w, h):
    """Model input size of a w x h image, as LocateAnything-3B's image processor computes it (downscale only above
    6,000 patches, then stretch each side up to a multiple of 28 px)."""
    if (w // PATCH) * (h // PATCH) > LIMIT:
        scale = math.sqrt(LIMIT / ((w // PATCH) * (h // PATCH)))
        w, h = int(w * scale), int(h * scale)
    return math.ceil(w / MERGE) * MERGE, math.ceil(h / MERGE) * MERGE


def unmerge_patches(tokens, gh, gw):
    """Inverse of the vision encoder's 2 x 2 patch merger: [gh/2 * gw/2, 4 * d] merged tokens -> [gh, gw, d] 14-px
    patch features."""
    n, d4 = tokens.shape
    if n != (gh // 2) * (gw // 2) or d4 % 4:
        raise ValueError(f'unmerge_patches: {tokens.shape} does not fit a {gh} x {gw} patch grid')
    d = d4 // 4
    return tokens.view(gh // 2, gw // 2, 2, 2, d).permute(0, 2, 1, 3, 4).reshape(gh, gw, d)


def tokens_to_squares(states, gh, gw):
    """[..., gh/2 * gw/2, c] states of 28-px tokens (row-major) -> [..., gh, gw, c]: each token's state copied to its 4
    squares."""
    lead, n, c = states.shape[:-2], states.shape[-2], states.shape[-1]
    if n != (gh // 2) * (gw // 2):
        raise ValueError(f'tokens_to_squares: {n} tokens for a {gh} x {gw} square grid')
    s = states.reshape(*lead, gh // 2, 1, gw // 2, 1, c).expand(*lead, gh // 2, 2, gw // 2, 2, c)
    return s.reshape(*lead, gh, gw, c)


# ------------------------------------------------------------------------------------------------------------ targets
def centre_targets(boxes, W, H):
    """Targets for one (image, category) row. boxes: xyxy pixel boxes in the original W x H image.
    Returns heat [gh, gw] (CenterNet Gaussian, 1 at centre squares), count [gh, gw] in {0, 1, 2}, offsets [gh, gw, 2, 2]
    (slot, axis x/y; bins 0..13, -1 where absent), the input size, the grid, the number of objects of the row and the
    number beyond capacity. Two centres in one square are ordered by x-bin, then y-bin: the order the 1-px bins
    resolve, so the slot of a centre never depends on sub-pixel x."""
    tw, th = input_size(W, H)
    gh, gw = th // PATCH, tw // PATCH
    sx, sy = tw / W, th / H
    heat = np.zeros((gh, gw), np.float32)
    cells = defaultdict(list)
    for b in boxes:
        # the centre of the visible part: a box reaching past the image edge is clipped to the image first
        x1, y1 = max(0.0, b[0]) * sx, max(0.0, b[1]) * sy
        x2, y2 = min(float(W), b[2]) * sx, min(float(H), b[3]) * sy
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f'centre_targets: box {b} has no visible area in a {W} x {H} image')
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        col, row = int(cx // PATCH), int(cy // PATCH)
        bx, by = int(cx - col * PATCH), int(cy - row * PATCH)
        if not (0 <= col < gw and 0 <= row < gh and 0 <= bx < BINS and 0 <= by < BINS):
            raise RuntimeError(f'centre_targets: centre ({cx}, {cy}) -> square ({row}, {col}) bins ({bx}, {by}) outside '
                               f'the {gh} x {gw} grid of a {W} x {H} image (box {b})')
        cells[(row, col)].append((bx, by))
        radius = max(0, int(gaussian_radius((math.ceil((y2 - y1) / PATCH), math.ceil((x2 - x1) / PATCH)))))
        draw_umich_gaussian(heat, (col, row), radius)
    count = np.zeros((gh, gw), np.int64)
    offsets = np.full((gh, gw, CAP, 2), -1, np.int64)
    lost = 0
    for (row, col), cs in cells.items():
        cs = sorted(cs)                                   # by x-bin, then y-bin
        count[row, col] = min(len(cs), CAP)
        lost += max(0, len(cs) - CAP)
        for k, (bx, by) in enumerate(cs[:CAP]):
            offsets[row, col, k, 0], offsets[row, col, k, 1] = bx, by
    if (count > 0).sum() != (heat == 1).sum():
        raise RuntimeError('centre_targets: occupied squares and heat peaks disagree')
    return dict(heat=heat, count=count, offsets=offsets, input_size=(tw, th), grid=(gh, gw), objects=len(boxes), lost=lost)


# --------------------------------------------------------------------------------------------------------------- head
def sine_position(gh, gw, d, device):
    """Fixed 2-D sine position code [gh * gw, d] (half the channels for rows, half for columns)."""
    if d % 4:
        raise ValueError('sine_position needs d divisible by 4')
    q = d // 4
    freq = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    ys, xs = torch.meshgrid(torch.arange(gh, device=device, dtype=torch.float32),
                            torch.arange(gw, device=device, dtype=torch.float32), indexing='ij')
    ys, xs = ys.reshape(-1, 1) * freq, xs.reshape(-1, 1) * freq
    return torch.cat([ys.sin(), ys.cos(), xs.sin(), xs.cos()], dim=-1)


class LayerwiseNorm(nn.Module):
    """LayerNorm of each of n_layers stacked states separately, with its own gain and bias per layer:
    [..., n_layers * dim] (layer-major) -> the same shape."""

    def __init__(self, n_layers, dim):
        super().__init__()
        self.n, self.dim = n_layers, dim
        self.weight = nn.Parameter(torch.ones(n_layers, dim))
        self.bias = nn.Parameter(torch.zeros(n_layers, dim))

    def forward(self, x):
        lead = x.shape[:-1]
        if x.shape[-1] != self.n * self.dim:
            raise ValueError(f'LayerwiseNorm: last dimension {x.shape[-1]} is not {self.n} x {self.dim}')
        y = F.layer_norm(x.reshape(*lead, self.n, self.dim), (self.dim,)) * self.weight + self.bias
        return y.reshape(*lead, self.n * self.dim)


class OLAHead(nn.Module):
    """Read-out over 14-px squares (SFID's address head). depth 0: dot products between projected square features and
    the projected category state. depth > 0: SAM's two-way transformer between three output tokens plus the category
    token and the square features, then the same dot-product read-out on the updated features. SFID uses depth 2."""

    def __init__(self, vit_dim=1152, llm_dim=2048, n_layers=4, d=256, depth=0, heads=8, mlp=1024):
        super().__init__()
        self.depth, self.d = depth, d
        # Every source is layer-normalised before its projection: the ViT patch features, as LocateAnything-3B's own
        # projector does (mlp1 starts with a LayerNorm over the merged ViT features), and each LLM layer separately, as
        # DINOv2 normalises every intermediate layer it reads out, because residual-stream scales grow with depth and
        # one layer would otherwise dominate the projection by scale alone.
        self.vit_norm = nn.LayerNorm(vit_dim)
        self.llm_norm = LayerwiseNorm(n_layers, llm_dim)
        self.q_norm = LayerwiseNorm(n_layers, llm_dim)
        # The square projection W [vit | llm] + b is split into W_v vit + W_l llm: the LLM part is projected per 28-px token
        # and then copied to its four squares, which equals projecting the copied states (the copy commutes with a
        # linear map) at a quarter of the cost.
        self.vit_proj = nn.Linear(vit_dim, d)
        self.llm_proj = nn.Linear(n_layers * llm_dim, d, bias=False)
        self.square_norm = nn.LayerNorm(d)
        self.query = nn.Sequential(nn.Linear(n_layers * llm_dim, d), nn.LayerNorm(d))
        if depth > 0:
            self.tokens = nn.Embedding(3, d)
            self.transformer = TwoWayTransformer(depth=depth, embedding_dim=d, num_heads=heads, mlp_dim=mlp)
        self.occ = nn.Linear(d, d)
        self.cnt = nn.Linear(d, d)
        self.off_q = nn.Linear(d, d)
        self.off_out = nn.Linear(d, CAP * 2 * BINS)
        # Low-prior initialisation (CenterNet sets the heat-map bias to -2.19): about 5,000 squares per row are negative,
        # so occupancy starts at P = 0.01 and 'two centres' at P = 0.05; otherwise the negative focal term of an
        # absent row would dominate the first updates.
        self.occ_bias = nn.Parameter(torch.tensor(-4.6))
        self.cnt_bias = nn.Parameter(torch.tensor(-2.9))

    def squares(self, vit_sq, llm_tok, gh, gw):
        """Projected square features [B, gh*gw, d] from vit_sq [B, gh*gw, vit_dim] and llm_tok [B, gh/2*gw/2, n_layers*llm_dim].
        Computed once per image and shared by all its category rows."""
        B, S = vit_sq.shape[0], vit_sq.shape[1]
        if S != gh * gw or llm_tok.shape[:2] != (B, (gh // 2) * (gw // 2)):
            raise ValueError(f'OLAHead.squares: vit {tuple(vit_sq.shape)} llm {tuple(llm_tok.shape)} grid {gh}x{gw}')
        llm_sq = tokens_to_squares(self.llm_proj(self.llm_norm(llm_tok)), gh, gw).reshape(B, S, self.d)
        pos = sine_position(gh, gw, self.d, vit_sq.device).to(vit_sq.dtype)
        return self.square_norm(self.vit_proj(self.vit_norm(vit_sq)) + llm_sq) + pos

    def forward(self, f, q, gh, gw):
        """f [B, gh*gw, d] from squares(), q [B, n_layers*llm_dim] (one category row per batch entry) ->
        occupancy logits [B, S], count-2 logits [B, S], offset logits [B, S, CAP, 2, BINS]."""
        B, S = f.shape[0], f.shape[1]
        if S != gh * gw or q.shape[0] != B:
            raise ValueError(f'OLAHead: f {tuple(f.shape)} q {tuple(q.shape)} grid {gh}x{gw}')
        g = self.query(self.q_norm(q))
        if self.depth == 0:
            g_occ, g_cnt, g_off = g, g, g
        else:
            pos = sine_position(gh, gw, self.d, f.device).to(f.dtype)
            tokens = torch.cat([g[:, None], self.tokens.weight[None].expand(B, -1, -1)], dim=1)
            image = f.transpose(1, 2).reshape(B, self.d, gh, gw)
            pe = pos.t().reshape(1, self.d, gh, gw).expand(B, -1, -1, -1)
            hs, f = self.transformer(image, pe, tokens)
            g_occ, g_cnt, g_off = hs[:, 1], hs[:, 2], hs[:, 3]
        scale = 1.0 / math.sqrt(self.d)
        occ = (f * self.occ(g_occ)[:, None]).sum(-1) * scale + self.occ_bias
        cnt = (f * self.cnt(g_cnt)[:, None]).sum(-1) * scale + self.cnt_bias
        off = self.off_out(f * self.off_q(g_off)[:, None]).view(B, S, CAP, 2, BINS)
        return occ, cnt, off


# --------------------------------------------------------------------------------------------------------------- loss
def ola_row_losses(occ, cnt, off, heat, count, offsets, n_objects):
    """Per-row loss terms. Inputs: occ, cnt [R, S]; off [R, S, CAP, 2, BINS]; heat [R, S]; count [R, S]; offsets
    [R, S, CAP, 2]; n_objects [R] (ground-truth boxes of each row's category; 0 for an absent row). For each row:
      occupancy  CenterNet's penalty-reduced focal loss summed over the row's squares, divided by max(1, n_objects),
                 so an absent row adds its negative terms undivided;
      count      mean binary cross-entropy for 'two centres' over the row's occupied squares (0 if none);
      offsets    mean cross-entropy over the row's present (centre, axis) bins (0 if none).
    The caller sums the rows of an image and averages over the images of a batch. Returns three [R] tensors."""
    if not (torch.isfinite(occ).all() and torch.isfinite(cnt).all() and torch.isfinite(off).all()):
        raise FloatingPointError('ola_row_losses: non-finite head output')
    if len(n_objects) != occ.shape[0]:
        raise ValueError(f'ola_row_losses: {len(n_objects)} object counts for {occ.shape[0]} rows')
    l_occ, l_cnt, l_off = [], [], []
    for r in range(occ.shape[0]):
        pred = _sigmoid(occ[r].float().clone())
        # _neg_loss (unchanged copy) divides by max(number of centre squares, 1); multiplying back gives the exact sum
        total = _neg_loss(pred, heat[r].float()) * heat[r].eq(1).sum().clamp_min(1)
        l_occ.append(total / max(1, int(n_objects[r])))
        occupied = count[r] > 0
        l_cnt.append(F.binary_cross_entropy_with_logits(cnt[r].float()[occupied], (count[r][occupied] == 2).float())
                     if occupied.any() else occ.new_zeros(()))
        mask = offsets[r] >= 0
        l_off.append(F.cross_entropy(off[r].float()[mask], offsets[r][mask]) if mask.any() else occ.new_zeros(()))
    return torch.stack(l_occ), torch.stack(l_cnt), torch.stack(l_off)
