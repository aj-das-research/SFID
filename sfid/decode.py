# SFID release. Copied from the SFID research repository, eval/ola/decode.py @ 66bfa60, and edited minimally.
# Edits: the import points at sfid.address_head; the docstring no longer cites internal notes. decode_marks is unchanged.
"""Draft decoding of the address head (inference only).

Each 14-px square has a first centre scored P(>= 1 centre) = p and a second scored P(2 centres) = p x P(two | occupied);
a centre is kept when its score >= tau. Its position is the posterior mean of each axis' 14-bin distribution:
sum_b softmax(logits)_b x (b + 0.5) pixels from the square's corner. The posterior mean is the Bayes estimate under
squared error. With a sharp distribution it is the mode, and with a flat one it is the square's centre, which maximises
the chance of landing inside a small object whose centre is uniform in the square.
"""
import torch

from .address_head import BINS, CAP, PATCH


def decode_marks(occ, cnt, off, gh, gw, tau, scale_xy):
    """Marks for one row (occ, cnt [S]; off [S, CAP, 2, BINS]) in the original image's pixels;
    scale_xy = (input width / W, input height / H). Returns a float tensor [M, 4] of (x, y, score, slot)."""
    if occ.shape != (gh * gw,) or off.shape != (gh * gw, CAP, 2, BINS):
        raise ValueError(f'decode_marks: occ {tuple(occ.shape)} off {tuple(off.shape)} grid {gh}x{gw}')
    p = torch.sigmoid(occ.float())
    scores = (p, p * torch.sigmoid(cnt.float()))
    centres = torch.arange(BINS, device=off.device, dtype=torch.float32) + 0.5
    pos = (torch.softmax(off.float(), dim=-1) * centres).sum(-1)         # [S, CAP, 2]: expected offset in input px
    out = []
    for k, sc in enumerate(scores):
        idx = torch.nonzero(sc >= tau).flatten()
        row, col = (idx // gw).float(), (idx % gw).float()
        x = (col * PATCH + pos[idx, k, 0]) / scale_xy[0]
        y = (row * PATCH + pos[idx, k, 1]) / scale_xy[1]
        out.append(torch.stack([x, y, sc[idx], torch.full_like(x, float(k))], dim=-1))
    return torch.cat(out, dim=0)
