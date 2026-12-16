# SFID release. Copied from the SFID research repository, eval/ola4/sfid_pixref.py @ a40ac60, and edited minimally.
# Edits: the import of PixRef points at sfid.refiner; load() is replaced by sfid.weights (the release ships the heads as
# safetensors); the module docstring describes the rule instead of the research files; the KeyError of refine() also
# says how to decode without the refiner. iou, iomin, answer, image_tensor, refine, items and select are otherwise
# unchanged. The same functions served the paper's offline application and its timed one-pass runtime.
"""SFID's pixel-level refinement and selection.

Per candidate (its label, the set verifier's unquantized corrected box 'box' and its many-to-one confidence 'conf_o2m'):
  refine  the pixel refiner reads the box at full image resolution and returns a refined box and a quality score p
          (sfid/refiner.py: a crop of twice the box's longer side, at least 32 px, resampled to 128 px);
  box     the refiner's box when the corrected box's longer side is below `gate` px, the corrected box otherwise;
  score   conf_o2m^(1 - w) x max(p, 1e-6)^w;
  output  a candidate that keeps the corrected box outputs it as the grounder writes boxes: its answer in LA's 0-1000
          bins, parsed back by LA's native parser. A refined candidate outputs the refiner's box in pixels: the refiner
          does not decode coordinate tokens, so its box is not put on the grounder's 1/1000 grid.
          quantize_refined=True writes it in LA's bins instead.
Selection: candidates in decreasing score (stable), each dropped when a kept candidate of its label overlaps its
unquantized box by IoU >= theta or by intersection over the smaller box >= kappa (None = off); the kept ones with
score >= tau_final are the output. No fallback path: unknown categories and non-finite values raise.
"""
import math

import numpy as np
import torch

from . import refiner as P


def iou(a, b):
    """Copy of the research eval/ola/box_step.iou (git 05386ce)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def iomin(a, b):
    """Intersection over the smaller box's area (copy of the research selection's iomin)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min(max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]), max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
    return ix * iy / m if m > 0 else 0.0


def answer(label, box, W, H):
    """A box answer in PID's layout for a pixel box (LA's 0-1000 bins), as the grounder's tokenizer writes it."""
    v = [min(1000, max(0, round(box[0] * 1000 / W))), min(1000, max(0, round(box[1] * 1000 / H))),
         min(1000, max(0, round(box[2] * 1000 / W))), min(1000, max(0, round(box[3] * 1000 / H)))]
    return f'<ref>{label}</ref><box><{v[0]}><{v[1]}><{v[2]}><{v[3]}></box>'


def image_tensor(image, device):
    """PIL RGB image -> [3, H, W] float tensor (0..255) on the device, as PixRef was trained."""
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).to(device).float()


@torch.no_grad()
def refine(model, vocab, dataset, img, cands):
    """PixRef's boxes and scores for candidates with 'label' and 'box' (unquantized corrected box): two lists."""
    if not cands:
        return [], []
    keys = [(dataset, c['label']) for c in cands]
    missing = sorted({k for k in keys if k not in vocab})
    if missing:
        raise KeyError(f'categories not in the PixRef vocabulary: {missing} (the refiner knows {len(vocab)} '
                       f'(dataset, category) keys; decode with refine=False to skip it explicitly)')
    boxes = torch.tensor([c['box'] for c in cands], device=img.device, dtype=torch.float32)
    cats = torch.tensor([vocab[k] for k in keys], device=img.device, dtype=torch.long)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        ref, score = P.refine(model, img, boxes, cats)
    return ref.float().tolist(), score.float().tolist()


def items(cands, box_ref, p_ref, W, H, w, gate, quantize_refined=False):
    """Per candidate: label, the box the filters read (unquantized), the fused score, whether PixRef's box is used, the
    answer in LA's bins, and the prediction of a refined candidate (None when the answer is to be parsed)."""
    if not (len(cands) == len(box_ref) == len(p_ref)):
        raise ValueError(f'{len(cands)} candidates, {len(box_ref)} refined boxes, {len(p_ref)} scores')
    out = []
    for c, br, p in zip(cands, box_ref, p_ref):
        if not (math.isfinite(p) and all(math.isfinite(v) for v in br) and math.isfinite(c['conf_o2m'])):
            raise FloatingPointError(f"non-finite PixRef output or confidence for a {c['label']} candidate")
        b = c['box']
        use = max(b[2] - b[0], b[3] - b[1]) < gate
        box = list(br) if use else list(b)
        score = c['conf_o2m'] ** (1 - w) * max(p, 1e-6) ** w
        pred = dict(hbox=box, label=c['label']) if use and not quantize_refined else None
        out.append(dict(label=c['label'], box=box, score=score, refined=use, p_ref=p, answer=answer(c['label'], box, W, H),
                        pred=pred))
    return out


def select(its, theta, kappa, tau_final):
    """SFID's selection on the fused scores (module docstring): the output items, in decreasing score."""
    kept = []
    for it in sorted(its, key=lambda x: -x['score']):
        if any(k['label'] == it['label'] and ((theta is not None and iou(k['box'], it['box']) >= theta) or
                                              (kappa is not None and iomin(k['box'], it['box']) >= kappa)) for k in kept):
            continue
        kept.append(it)
    return [it for it in kept if it['score'] >= tau_final]
