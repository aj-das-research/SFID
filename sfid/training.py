# SFID release. Helpers shared by the trainers of the address head and the set verifier. Copied from the SFID research
# repository:
#   eval/ola/train_1a.py @ 3a6af32           HEADS, sha256, param_groups, pid_lr_factor, split_rows, truncate_log
#   eval/ola2/diag_score_ranking.py @ 3be7231 iou, greedy_labels, auroc
# Edits: the docstrings no longer cite internal runs; the code is unchanged. pid_lr_factor copies the schedule of
# mbzuai-oryx/PID @ 81dd3e89bd8f (Apache-2.0), src/refwave/train.py lines 320-326.
"""Optimizer groups, learning-rate schedule, resumable-log handling and held-out monitoring helpers of the trainers."""
import hashlib
import json
import math
from pathlib import Path

# the four heads of the research training: depth 0 or 2, supervised on present rows (a) or on every row (b);
# SFID uses L2a (depth 2, present rows)
HEADS = {'L0a': (0, 'a'), 'L0b': (0, 'b'), 'L2a': (2, 'a'), 'L2b': (2, 'b')}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def param_groups(head, base_fan_in):
    """AdamW groups with every weight matrix's learning rate scaled by min(1, base_fan_in / fan_in): the muP rule for
    Adam (Yang et al. 2022, Tensor Programs V, Table 3; microsoft/mup MuAdam) for matrices wider than the head. Under Adam
    each weight moves about lr per step, so a matrix with fan-in n moves its outputs by up to about lr * n * E|x| per
    step; with one rate, the 8,192-input projections of the LLM states moved the square features by about 30% per step.
    Matrices with fan-in <= base_fan_in, vectors (biases, norm gains, including the 2-D per-layer gains of
    LayerwiseNorm) and scalars keep the base rate. Only nn.Linear weights are matrices here."""
    import torch.nn as nn
    linear = {f'{m}.weight': mod.in_features for m, mod in head.named_modules() if isinstance(mod, nn.Linear)}
    groups = {}
    for name, p in head.named_parameters():
        scale = min(1.0, base_fan_in / linear[name]) if name in linear else 1.0
        groups.setdefault(scale, []).append((name, p))
    return [dict(params=[p for _, p in v], names=[n for n, _ in v], lr_scale=s) for s, v in sorted(groups.items())]


def pid_lr_factor(step, total_steps, warmup_ratio):
    """Copy of the schedule of PID's trainer (src/refwave/train.py @ 81dd3e8, lines 320-326), as a function of the
    number of optimizer steps already taken: linear warm-up, then cosine decay to 0.1 of the peak."""
    warmup = max(1, round(total_steps * warmup_ratio))
    if step < warmup:
        return max(step, 1) / warmup
    progress = min(1.0, (step - warmup) / max(total_steps - warmup, 1))
    return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2


def split_rows(rows, split, per_dataset):
    """Rows of one pack split, sorted by uid within each dataset; the first per_dataset of each (all when None)."""
    out = []
    for ds in ('DIOR', 'DOTAv2'):
        r = sorted((x for x in rows if x['split'] == split and x['dataset'] == ds), key=lambda x: x['uid'])
        out += r if per_dataset is None else r[:per_dataset]
    return out


def truncate_log(path, saved):
    """Cut log.jsonl back to the 'saved' event of the state being resumed (as PID's trainer truncates its curve), so a
    crash after a checkpoint leaves no step records that the resumed state never contained. Raises if that event is
    missing."""
    lines = path.read_text().splitlines() if path.exists() else []
    keep = None
    for i, line in enumerate(lines):
        e = json.loads(line)
        if e.get('event') == 'saved' and (e['epoch'], e['batch'], e['step']) == saved:
            keep = i
    if keep is None:
        raise RuntimeError(f'{path}: no saved event for the resumed state (epoch, batch, step) = {saved}')
    dropped = len(lines) - keep - 1
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(l + '\n' for l in lines[:keep + 1]))
    tmp.replace(path)
    return dropped


# ------------------------------------------------------------------- research diag_score_ranking.py (unchanged code)
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def greedy_labels(gt, preds, thr=0.5):
    """The benchmark's matching (GT boxes in annotation order, each takes the highest-IoU unused prediction of its label
    with IoU >= thr). Returns a 0/1 label per prediction."""
    used = [False] * len(preds)
    for g in gt:
        best, bi = -1.0, None
        for i, p in enumerate(preds):
            if used[i] or p['label'] != g['label']:
                continue
            v = iou(g['hbox'], p['hbox'])
            if v >= thr and v > best:
                best, bi = v, i
        if bi is not None:
            used[bi] = True
    return [int(u) for u in used]


def auroc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, rsum = 1, 0, 0.0
    while i < len(allv):                       # average ranks over ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (rank + rank + (j - i) - 1) / 2
        rsum += avg * sum(1 for k in range(i, j) if allv[k][1])
        rank += j - i
        i = j
    return (rsum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
