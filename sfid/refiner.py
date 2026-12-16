# SFID release. Copied from the SFID research repository, eval/ola4/pixref.py @ dfa32b6, and edited minimally.
# Edit: the first line of the module docstring names the module instead of its experiment. Every function and class
# is unchanged.
"""PixRef, SFID's pixel refiner: a pixel-level second look at SFID's candidate boxes.

SFID decides what and where at the grounder's 14-px resolution. PixRef reads each candidate's box at full image
resolution: a square crop around the box (side CTX x its longer side, at least S_MIN px), resampled to R x R pixels,
goes through an ImageNet ResNet trunk conditioned on the candidate's category and box geometry, and predicts
  - the object's box as four edge distances from the crop centre, each a distribution over BINS + 1 bin points on
    [0, 1] in units of half the crop side (distribution focal loss, GFL: Li et al., NeurIPS 2020, arXiv 2006.04388);
  - a quality score: the IoU of the refined box with a ground-truth object of the candidate's category, 0 when there is
    none (quality focal loss, GFL).
The crop is cut on the GPU with torchvision's roi_align from the whole image, for training and inference alike, so both
see the same resampling. Positions outside the image are zero before normalization.
No fallback paths: shape or value errors raise with context.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import roi_align, box_iou

CTX, S_MIN, R, BINS = 2.0, 32.0, 128, 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


# ------------------------------------------------------------------------------------------------------- geometry
def crop_windows(boxes):
    """[N, 4] xyxy candidate boxes (image px) -> [N, 4] square crop windows (cx -+ S/2, cy -+ S/2) and [N] sides S."""
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f'crop_windows: boxes of shape {tuple(boxes.shape)}')
    w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
    h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
    s = torch.clamp(CTX * torch.maximum(w, h), min=S_MIN)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    return torch.stack([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], 1), s


def cut(image, windows):
    """image [3, H, W] float (0..255) on the device, windows [N, 4] -> [N, 3, R, R] normalized crops."""
    rois = torch.cat([torch.zeros(len(windows), 1, device=windows.device, dtype=windows.dtype), windows], 1)
    crops = roi_align(image[None], rois, output_size=(R, R), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    return (crops - MEAN.to(crops)) / STD.to(crops)


def geometry(boxes, sides):
    """Conditioning features of each candidate: its width and height over the crop side, log side, log aspect."""
    w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
    h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
    return torch.stack([w / sides, h / sides, torch.log(sides / S_MIN), torch.log(w / h)], 1)


def edges_of(boxes, windows):
    """Distances from each crop centre to the four edges of `boxes`, in units of half the crop side: [N, 4] (l, t, r, b)."""
    cx, cy = (windows[:, 0] + windows[:, 2]) / 2, (windows[:, 1] + windows[:, 3]) / 2
    half = (windows[:, 2] - windows[:, 0]) / 2
    return torch.stack([(cx - boxes[:, 0]) / half, (cy - boxes[:, 1]) / half,
                        (boxes[:, 2] - cx) / half, (boxes[:, 3] - cy) / half], 1)


def boxes_of(edges, windows):
    """Inverse of edges_of."""
    cx, cy = (windows[:, 0] + windows[:, 2]) / 2, (windows[:, 1] + windows[:, 3]) / 2
    half = (windows[:, 2] - windows[:, 0]) / 2
    return torch.stack([cx - edges[:, 0] * half, cy - edges[:, 1] * half, cx + edges[:, 2] * half,
                        cy + edges[:, 3] * half], 1)


# ------------------------------------------------------------------------------------------------------------ model
class PixRef(nn.Module):
    def __init__(self, n_categories, depth=18, weights=None, emb=64, width=256):
        super().__init__()
        net = {18: torchvision.models.resnet18, 34: torchvision.models.resnet34}[depth]()
        if weights is not None:
            net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
        self.layer3, self.layer4 = net.layer3, net.layer4
        c3, c4 = (256, 512)
        self.cat = nn.Embedding(n_categories, emb)
        self.cond = nn.Sequential(nn.Linear(emb + 4, 256), nn.ReLU(inplace=True), nn.Linear(256, 2 * width))
        self.fuse = nn.Conv2d(c3 + c4, width, 1)
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(32, width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(32, width), nn.ReLU(inplace=True))
        side = R // 16  # layer3 stride
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(width * side * side, 1024), nn.ReLU(inplace=True),
                                nn.Linear(1024, 1024), nn.ReLU(inplace=True))
        self.box = nn.Linear(1024, 4 * (BINS + 1))
        self.score = nn.Linear(1024, 1)
        nn.init.zeros_(self.cond[-1].weight)
        nn.init.zeros_(self.cond[-1].bias)
        nn.init.constant_(self.score.bias, -4.0)
        self.register_buffer('proj', torch.linspace(0, 1, BINS + 1), persistent=False)

    def forward(self, crops, cats, geom):
        x3 = self.layer3(self.stem(crops))
        x4 = self.layer4(x3)
        x = self.fuse(torch.cat([x3, F.interpolate(x4, size=x3.shape[-2:], mode='nearest')], 1))
        g, b = self.cond(torch.cat([self.cat(cats), geom], 1)).chunk(2, 1)
        x = x * (1 + g[:, :, None, None]) + b[:, :, None, None]
        h = self.fc(self.body(x))
        logits = self.box(h).view(-1, 4, BINS + 1)
        edges = (logits.float().softmax(-1) * self.proj).sum(-1)
        return dict(box_logits=logits, edges=edges, score_logit=self.score(h).squeeze(1))


# ------------------------------------------------------------------------------------------------------------ losses
def dfl_loss(logits, target):
    """Distribution focal loss over BINS + 1 bin points on [0, 1]; target [N, 4] in [0, 1]."""
    t = target.clamp(0, 1 - 1e-4) * BINS
    left = t.floor().long()
    wl = (left + 1).float() - t
    lp = F.log_softmax(logits.float(), -1)
    return -(wl * lp.gather(-1, left[..., None]).squeeze(-1) + (1 - wl) * lp.gather(-1, (left + 1)[..., None]).squeeze(-1)).mean(-1)


def giou_loss(a, b):
    return torchvision.ops.generalized_box_iou_loss(a.float(), b.float(), reduction='none')


def qfl_loss(logit, target, beta=2.0):
    """Quality focal loss: binary cross entropy against a soft IoU target, weighted by |target - sigma|^beta."""
    p = torch.sigmoid(logit.float())
    return F.binary_cross_entropy_with_logits(logit.float(), target, reduction='none') * (target - p).abs().pow(beta)


def pairwise_iou(a, b):
    return box_iou(a.float(), b.float())


def check_finite(name, t):
    if not torch.isfinite(t).all():
        raise FloatingPointError(f'{name}: non-finite values ({(~torch.isfinite(t)).sum().item()} of {t.numel()})')
    return t


def refine(model, image, boxes, cats, chunk=1024, tta=False):
    """Inference: image [3, H, W] float 0..255 on the model's device, boxes [N, 4] xyxy, cats [N] long ->
    refined boxes [N, 4] and quality scores [N] (sigmoid). tta: the edges and scores averaged over the four flips of
    each crop (identity, left-right, up-down, both), each flip's edges mapped back."""
    out_b, out_s = [], []
    for s0 in range(0, len(boxes), chunk):
        b = boxes[s0:s0 + chunk]
        win, side = crop_windows(b)
        crops, c, g = cut(image, win), cats[s0:s0 + chunk], geometry(b, side)
        if not tta:
            o = model(crops, c, g)
            edges, score = o['edges'], torch.sigmoid(o['score_logit'].float())
        else:
            es, ss = [], []
            for dims, perm in (((), [0, 1, 2, 3]), ((-1,), [2, 1, 0, 3]), ((-2,), [0, 3, 2, 1]), ((-2, -1), [2, 3, 0, 1])):
                o = model(crops.flip(dims) if dims else crops, c, g)
                es.append(o['edges'][:, perm])
                ss.append(torch.sigmoid(o['score_logit'].float()))
            edges, score = torch.stack(es).mean(0), torch.stack(ss).mean(0)
        out_b.append(boxes_of(edges, win))
        out_s.append(score)
    if not out_b:
        return boxes.new_zeros(0, 4), boxes.new_zeros(0)
    return check_finite('refined boxes', torch.cat(out_b)), check_finite('scores', torch.cat(out_s))
