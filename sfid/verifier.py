# SFID release. Copied from the SFID research repository, eval/ola3/second_stage.py @ 5df05c5, and edited minimally.
# Edits: the import of the address-head helpers points at sfid.address_head; the module docstring describes the
# verifier instead of its development history, and two function docstrings lose a note on that history. The code of
# every function and class is unchanged.
"""SFID's set verifier: rescores the candidates of one image as a set and corrects their boxes.

Per candidate it reads the grounder's final states at the four coordinate slots of its box segment, ViT and LLM features
pooled inside the box and inside the box enlarged CTX times about its centre, the decision state of its category, and
14 scalars of its geometry and scores. Each source is projected and layer-normalised on its own before the sources are
summed. A set encoder (SET_LAYERS pre-norm transformer layers over all candidates of the image) adds to each head's
attention logits a bias from pairwise features: IoU, the share of the smaller box covered, same category, and their
products; the bias weights are learned and start at zero. Two confidence heads follow:
  - one-to-one: per ground-truth object only the candidate whose corrected box overlaps it most is a positive (greedy
    one-to-one matching at IoU >= POS_IOU); duplicates are negatives;
  - many-to-one (the confidence SFID uses): every candidate overlapping a same-category object by >= POS_IOU is a positive.
One round of box corrections (corner offsets) is predicted. Ground-truth boxes are clipped to the image. The loss terms
are returned as sums with their counts, so the trainer normalises over the batch and per dataset.
Boxes are in original-image pixels throughout; RoI pooling maps them to the model's input grid per axis.
There is no fallback path: shape errors and non-finite values raise with context.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, generalized_box_iou_loss, roi_align

from .address_head import MERGE, PATCH, LayerwiseNorm

LLM_LAYERS = (9, 18, 27, 36)      # the stacked image-token and query states of eval/ola/backbone.first_step
ROI_LAYERS = (18, 36)             # the image-token layers pooled for each box
DELTA_STD = 0.1                   # corner corrections are coded in units of 0.1 box side
N_SCALARS = 14
N_PAIR = 5                        # pairwise features of the set encoder's attention bias
POS_IOU = 0.5                     # a candidate can be a positive when its box overlaps a same-category object by >= 0.5
REG_IOU = 0.4                     # candidates whose input box overlaps by >= 0.4 train the corrections
CTX = 2.0                         # the context box is the box enlarged CTX times about its centre
W_O2O, W_O2M, W_L1, W_GIOU = 1.0, 0.5, 2.0, 2.0


# ------------------------------------------------------------------------------------------------------- box coding
def encode(boxes, targets):
    """Corner corrections that move boxes [N, 4] onto targets [N, 4] (xyxy, pixels), in units of DELTA_STD side."""
    w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
    h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
    d = torch.stack([(targets[:, 0] - boxes[:, 0]) / w, (targets[:, 1] - boxes[:, 1]) / h,
                     (targets[:, 2] - boxes[:, 2]) / w, (targets[:, 3] - boxes[:, 3]) / h], dim=-1)
    return d / DELTA_STD


def decode(boxes, deltas, W, H):
    """Apply corner corrections; corners sorted, clipped to the W x H image, each side at least 1 px."""
    w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
    h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
    d = deltas * DELTA_STD
    xs = torch.stack([boxes[:, 0] + d[:, 0] * w, boxes[:, 2] + d[:, 2] * w], dim=-1).sort(dim=-1).values
    ys = torch.stack([boxes[:, 1] + d[:, 1] * h, boxes[:, 3] + d[:, 3] * h], dim=-1).sort(dim=-1).values
    x1, x2 = xs[:, 0].clamp(0.0, W - 1.0), xs[:, 1].clamp(1.0, float(W))
    y1, y2 = ys[:, 0].clamp(0.0, H - 1.0), ys[:, 1].clamp(1.0, float(H))
    x2 = torch.maximum(x2, x1 + 1.0)
    y2 = torch.maximum(y2, y1 + 1.0)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def clip_boxes(boxes, W, H):
    """Boxes [N, 4] clipped to the W x H image (targets outside it cannot be reached: decode clips)."""
    return torch.stack([boxes[:, 0].clamp(0.0, float(W)), boxes[:, 1].clamp(0.0, float(H)),
                        boxes[:, 2].clamp(0.0, float(W)), boxes[:, 3].clamp(0.0, float(H))], dim=-1)


def context_boxes(boxes, W, H, factor=CTX):
    """The boxes enlarged factor times about their centres, clipped to the image."""
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    hw = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0) * factor / 2
    hh = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0) * factor / 2
    return clip_boxes(torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], dim=-1), W, H)


def scalars(boxes, W, H, mark_xy, mark_score, p_box, presence, slot):
    """[N, N_SCALARS] scalar features of drafted boxes (pixels of a W x H image)."""
    w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
    h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    pb = p_box.clamp(1e-6, 1 - 1e-6)
    out = torch.stack([boxes[:, 0] / W, boxes[:, 1] / H, boxes[:, 2] / W, boxes[:, 3] / H,
                       torch.log(w / W), torch.log(h / H), torch.log(w / h),
                       (mark_xy[:, 0] - cx) / w, (mark_xy[:, 1] - cy) / h,
                       mark_score, torch.log(mark_score.clamp_min(1e-6)), torch.log(pb / (1 - pb)),
                       presence.clamp(-20.0, 20.0) / 10.0, slot], dim=-1)
    if out.shape[-1] != N_SCALARS or not torch.isfinite(out).all():
        raise FloatingPointError(f'second stage scalars: shape {tuple(out.shape)} or non-finite values')
    return out


def pair_features(boxes, rows):
    """[N, N, N_PAIR]: IoU, intersection over the smaller box's area, same category (rows: category row per box),
    same x IoU, same x covered share."""
    iou = box_iou(boxes, boxes)
    lt = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    rb = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    inter = (rb - lt).clamp_min(0.0).prod(-1)
    area = (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
    cover = inter / torch.minimum(area[:, None], area[None, :]).clamp_min(1e-6)
    same = (rows[:, None] == rows[None, :]).float()
    return torch.stack([iou, cover, same, same * iou, same * cover], dim=-1)


# ----------------------------------------------------------------------------------------------------------- model
class RoIBranch(nn.Module):
    """ViT (14-px patches) and LLM image-token features pooled in boxes, each projected and layer-normalised."""

    def __init__(self, vit_dim, llm_dim, d, roi_vit, roi_llm, bin_dim):
        super().__init__()
        self.roi_vit, self.roi_llm = roi_vit, roi_llm
        self.vit_bin = nn.Linear(vit_dim, bin_dim)
        self.vit_proj = nn.Linear(roi_vit * roi_vit * bin_dim, d)
        self.vit_out = nn.LayerNorm(d)
        self.llm_bin = nn.Linear(len(ROI_LAYERS) * llm_dim, bin_dim)
        self.llm_proj = nn.Linear(roi_llm * roi_llm * bin_dim, d)
        self.llm_out = nn.LayerNorm(d)

    def forward(self, vit_map, llm_map, rois):
        """rois [N, 5] (0, x1, y1, x2, y2) in model-input pixels -> ([N, d] ViT, [N, d] LLM)."""
        v = roi_align(vit_map, rois, output_size=self.roi_vit, spatial_scale=1.0 / PATCH, sampling_ratio=2, aligned=True)
        v = self.vit_out(self.vit_proj(F.gelu(self.vit_bin(v.flatten(2).transpose(1, 2))).flatten(1)))
        t = roi_align(llm_map, rois, output_size=self.roi_llm, spatial_scale=1.0 / MERGE, sampling_ratio=2, aligned=True)
        t = self.llm_out(self.llm_proj(F.gelu(self.llm_bin(t.flatten(2).transpose(1, 2))).flatten(1)))
        return v, t


class SetLayer(nn.Module):
    """Pre-norm transformer layer over the candidates of one image, with an additive attention bias per head."""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, bias):
        """x [1, N, d]; bias [heads, N, N] (added to the attention logits)."""
        h = self.n1(x)
        a, _ = self.attn(h, h, h, attn_mask=bias, need_weights=False)
        x = x + a
        return x + self.ff(self.n2(x))


class SecondStage(nn.Module):
    def __init__(self, vit_dim=1152, llm_dim=2048, d=256, roi_vit=4, roi_llm=2, bin_dim=64, hidden=512,
                 set_layers=2, heads=8, ff=512):
        super().__init__()
        self.llm_dim, self.d, self.heads = llm_dim, d, heads
        self.lane_norm = nn.LayerNorm(llm_dim)
        self.lane_proj = nn.Linear(4 * llm_dim, d)
        self.lane_out = nn.LayerNorm(d)
        self.q_norm = LayerwiseNorm(len(LLM_LAYERS), llm_dim)
        self.q_proj = nn.Linear(len(LLM_LAYERS) * llm_dim, d)
        self.q_out = nn.LayerNorm(d)
        self.vit_norm = nn.LayerNorm(vit_dim)
        self.llm_norm = LayerwiseNorm(len(ROI_LAYERS), llm_dim)
        self.inside = RoIBranch(vit_dim, llm_dim, d, roi_vit, roi_llm, bin_dim)
        self.around = RoIBranch(vit_dim, llm_dim, d, roi_vit, roi_llm, bin_dim)
        self.scal = nn.Sequential(nn.Linear(N_SCALARS, d), nn.GELU(), nn.Linear(d, d))
        self.scal_out = nn.LayerNorm(d)
        self.f_norm = nn.LayerNorm(d)
        self.embed = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.pair = nn.Linear(N_PAIR, heads, bias=False)
        self.set_layers = nn.ModuleList([SetLayer(d, heads, ff) for _ in range(set_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.head_o2o = nn.Linear(d, 1)
        self.head_o2m = nn.Linear(d, 1)
        self.delta = nn.Linear(d, 4)
        # The attention bias starts at zero (plain attention); the corrections start at zero (PID's box); the
        # confidences start at a low prior, since most candidates are not positives.
        nn.init.zeros_(self.pair.weight)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.constant_(self.head_o2o.bias, -2.0)
        nn.init.constant_(self.head_o2m.bias, -2.0)

    def maps(self, vit_sq, img_states, gh, gw):
        """Per-image feature maps: vit_sq [gh*gw, vit_dim] (14-px patches, row-major), img_states [len(LLM_LAYERS),
        gh/2*gw/2, llm_dim] -> ViT map [1, vit_dim, gh, gw] and LLM map [1, 2*llm_dim, gh/2, gw/2]. Unchanged."""
        if vit_sq.shape[0] != gh * gw or img_states.shape[:2] != (len(LLM_LAYERS), (gh // 2) * (gw // 2)):
            raise ValueError(f'second stage maps: vit {tuple(vit_sq.shape)} llm {tuple(img_states.shape)} grid {gh}x{gw}')
        vit_map = self.vit_norm(vit_sq).t().reshape(1, -1, gh, gw)
        sel = torch.stack([img_states[LLM_LAYERS.index(l)] for l in ROI_LAYERS], dim=1)   # [n_tok, 2, llm_dim]
        llm = self.llm_norm(sel.reshape(sel.shape[0], -1))                                     # [n_tok, 2*llm_dim]
        llm_map = llm.t().reshape(1, -1, gh // 2, gw // 2)
        return vit_map, llm_map

    def forward(self, lanes, q, vit_map, llm_map, boxes, scale_xy, W, H, mark_xy, mark_score, p_box, presence, slot,
                rows):
        """All candidates of one image. lanes [N, 4, llm_dim]; q [N, len(LLM_LAYERS)*llm_dim] (each candidate's
        category row); boxes [N, 4] (PID's box, original pixels); scale_xy = (input width / W, input height / H);
        rows [N] (category row index; equal rows = same category). Returns a dict: boxes_in, logit (one-to-one),
        logit_o2m, delta, refined."""
        N = boxes.shape[0]
        if lanes.shape != (N, 4, self.llm_dim) or q.shape[0] != N or rows.shape != (N,):
            raise ValueError(f'second stage: lanes {tuple(lanes.shape)} q {tuple(q.shape)} rows {tuple(rows.shape)} '
                             f'boxes {tuple(boxes.shape)}')
        lane_f = self.lane_out(self.lane_proj(self.lane_norm(lanes).reshape(N, -1)))
        q_f = self.q_out(self.q_proj(self.q_norm(q)))
        sx, sy = scale_xy
        scale = boxes.new_tensor([sx, sy, sx, sy])
        zero = boxes.new_zeros(N, 1)
        v_in, t_in = self.inside(vit_map, llm_map, torch.cat([zero, boxes * scale], dim=1))
        v_ctx, t_ctx = self.around(vit_map, llm_map, torch.cat([zero, context_boxes(boxes, W, H) * scale], dim=1))
        sc = self.scal_out(self.scal(scalars(boxes, W, H, mark_xy, mark_score, p_box, presence, slot)))
        f = self.f_norm(lane_f + v_in + t_in + v_ctx + t_ctx + sc)
        z = self.embed(torch.cat([f, f * q_f], dim=-1))[None]
        bias = self.pair(pair_features(boxes, rows)).permute(2, 0, 1).contiguous()    # [heads, N, N]
        for layer in self.set_layers:
            z = layer(z, bias)
        z = self.out_norm(z[0])
        logit, logit_o2m, delta = self.head_o2o(z).squeeze(-1), self.head_o2m(z).squeeze(-1), self.delta(z)
        if not (torch.isfinite(logit).all() and torch.isfinite(logit_o2m).all() and torch.isfinite(delta).all()):
            raise FloatingPointError('second stage: non-finite output')
        return dict(boxes_in=boxes, logit=logit, logit_o2m=logit_o2m, delta=delta, refined=decode(boxes, delta, W, H))


# ---------------------------------------------------------------------------------------------- matching and loss
def iou_same(boxes, labels, gt_boxes, gt_labels):
    """[N, G] IoU, -1 where the labels differ (labels and gt_labels are lists of strings)."""
    full = box_iou(boxes, gt_boxes)
    same = torch.tensor([[a == b for b in gt_labels] for a in labels], device=boxes.device)
    return torch.where(same, full, full.new_full((), -1.0))


def match(boxes, labels, gt_boxes, gt_labels):
    """Many-to-one: for each box, the same-label ground-truth box of highest IoU: (iou [N], index [N]; index -1 when
    the label has no ground-truth box)."""
    N = boxes.shape[0]
    iou = boxes.new_zeros(N)
    idx = torch.full((N,), -1, dtype=torch.long, device=boxes.device)
    if N == 0 or not gt_labels:
        return iou, idx
    best, arg = iou_same(boxes, labels, gt_boxes, gt_labels).max(dim=1)
    has = best >= 0
    iou[has] = best[has]
    idx[has] = arg[has]
    return iou, idx


def one_to_one(boxes, labels, gt_boxes, gt_labels, thr=POS_IOU):
    """Greedy one-to-one matching: (box, same-label object) pairs with IoU >= thr in descending IoU order, each box and
    each object used once. Returns (iou [N], index [N]); index -1 for boxes without an object."""
    N = boxes.shape[0]
    iou = boxes.new_zeros(N)
    idx = torch.full((N,), -1, dtype=torch.long, device=boxes.device)
    if N == 0 or not gt_labels:
        return iou, idx
    full = iou_same(boxes, labels, gt_boxes, gt_labels)
    pairs = (full >= thr).nonzero()
    if pairs.numel() == 0:
        return iou, idx
    vals = full[pairs[:, 0], pairs[:, 1]]
    used_b, used_g = set(), set()
    for k in torch.argsort(vals, descending=True).tolist():
        b, g = int(pairs[k, 0]), int(pairs[k, 1])
        if b in used_b or g in used_g:
            continue
        used_b.add(b)
        used_g.add(g)
        iou[b] = vals[k]
        idx[b] = g
    return iou, idx


def qfl_sum(logit, target):
    """Quality focal loss (Li et al. 2020, GFL), summed: BCE against the target IoU times |sigmoid - target|^2."""
    p = torch.sigmoid(logit)
    return (F.binary_cross_entropy_with_logits(logit, target, reduction='none') * (p - target).abs().pow(2)).sum()


def image_terms(res, labels, gt_boxes, gt_labels, W, H):
    """Loss sums of one image and their counts (the trainer normalises over the batch, per dataset):
    qfl_o2o / n_o2o, qfl_o2m / n_o2m, l1 / n_reg, giou / n_reg. Targets use ground-truth boxes clipped to the image."""
    g = clip_boxes(gt_boxes, W, H)
    refined = res['refined']
    iou_in, idx = match(res['boxes_in'], labels, g, gt_labels)
    pos = iou_in >= POS_IOU
    t_m = torch.zeros_like(res['logit_o2m'])
    if pos.any():
        t_m[pos] = box_iou(refined[pos].detach(), g[idx[pos]]).diagonal().clamp(0.0, 1.0)
    iou_o, _ = one_to_one(refined.detach(), labels, g, gt_labels)
    t_o = iou_o.clamp(0.0, 1.0)
    reg = iou_in >= REG_IOU
    if reg.any():
        gr = g[idx[reg]]
        l1 = (res['delta'][reg] - encode(res['boxes_in'][reg], gr)).abs().sum(-1).sum()
        giou = generalized_box_iou_loss(refined[reg], gr, reduction='sum')
    else:
        l1 = giou = res['logit'].new_zeros(())
    out = dict(qfl_o2o=qfl_sum(res['logit'], t_o), n_o2o=int((t_o > 0).sum()),
               qfl_o2m=qfl_sum(res['logit_o2m'], t_m), n_o2m=int(pos.sum()), l1=l1, giou=giou, n_reg=int(reg.sum()))
    for k in ('qfl_o2o', 'qfl_o2m', 'l1', 'giou'):
        if not torch.isfinite(out[k]):
            raise FloatingPointError(f'second stage loss term {k} is not finite: {out}')
    return out


def batch_loss(terms, datasets):
    """terms: image_terms of the batch's images; datasets: their dataset names. Each dataset's terms are summed and
    divided by its counts; the datasets present are averaged with equal weight. Returns (loss, per-dataset values)."""
    total, report = 0.0, {}
    for ds in sorted(set(datasets)):
        sel = [t for t, d in zip(terms, datasets) if d == ds]
        n = {k: max(1, sum(t[k] for t in sel)) for k in ('n_o2o', 'n_o2m', 'n_reg')}
        o2o = sum(t['qfl_o2o'] for t in sel) / n['n_o2o']
        o2m = sum(t['qfl_o2m'] for t in sel) / n['n_o2m']
        l1 = sum(t['l1'] for t in sel) / n['n_reg']
        giou = sum(t['giou'] for t in sel) / n['n_reg']
        total = total + W_O2O * o2o + W_O2M * o2m + W_L1 * l1 + W_GIOU * giou
        report[ds] = dict(o2o=float(o2o.detach()), o2m=float(o2m.detach()), l1=float(l1.detach()),
                          giou=float(giou.detach()), **{k: sum(t[k] for t in sel) for k in ('n_o2o', 'n_o2m', 'n_reg')})
    total = total / max(1, len(report))
    if not torch.isfinite(total):
        raise FloatingPointError(f'second stage batch loss is not finite: {report}')
    return total, report
