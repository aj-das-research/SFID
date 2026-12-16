# SFID release. The paper's detection metric, its bootstrap over test images and the paired bootstrap. iou and
# match_counts are new code of this release, written from the metric's definition; tests/test_scoring.py pins their
# behaviour. On every system of the paper's Tables 1 and 5 this module reproduces the per-image counts and the reported
# values of the paper's harness (SFID research repository, eval/release/check_scoring.py). The rest is copied, with the
# edits listed, from the SFID research repository (whose harness is adapted from mbzuai-oryx/PID @ 81dd3e89bd8f,
# paper_evaluation/LA-Rex-Protocol-Eval-v3, Apache-2.0):
#   eval/la_rex_dev/scoring.py @ 043c354    THRESHOLDS, prf, aggregate, score (edits: the class-aware counts come from
#                                            match_counts; score() takes no detector threshold or native cap, which only
#                                            the detector baselines used, and checks every box)
#   eval/wsp/bootstrap_se.py @ fc7f57b      arrays, metrics, bootstrap (edit: the threshold keys are the constant
#                                            THR_KEYS that score() writes, instead of a global set by arrays())
#   eval/analysis/paired_vs_sfid.py @ ef37b6c  paired_bootstrap (the difference statistics of its main())
"""Dense detection metric of the benchmarks, class-aware.

Per image and IoU threshold t in 0.50, 0.55, ..., 0.95, predictions are matched one to one to the annotations of their
own category (match_counts): the annotations are visited in their order, and each takes, among the predictions not yet
matched, the one of highest IoU with it (the earliest one among equal IoUs) if that IoU is at least t. Precision is
matches / predictions and recall matches / annotations, each 0 when its denominator is 0; a prediction with invalid
geometry counts as a prediction that matches nothing. F1 at t is the harmonic mean of the image-averaged precision and
the image-averaged recall, and mF1 is the mean F1 over the ten thresholds. Bootstrap SDs resample the test images
(B resamples, fixed seed); a paired difference applies the same resamples to both systems.
"""
import math
from collections import defaultdict
from statistics import mean

import numpy as np

THRESHOLDS = tuple(n/100 for n in range(50, 100, 5))
THR_KEYS = tuple(str(t) for t in THRESHOLDS)     # the per-image score keys: '0.5', '0.55', ..., '0.95'


# ------------------------------------------------------------------------------------- new: iou and match_counts
def iou(a, b):
    """IoU of two boxes [x1, y1, x2, y2] in continuous pixel coordinates; 0.0 when the union has no positive area."""
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_counts(gts, preds, thresholds=THRESHOLDS):
    """One-to-one matches between the annotations and the predictions of one category, at each threshold.

    Annotations are visited in their order; each takes the unmatched prediction of highest IoU with it, the earliest
    in prediction order among equal IoUs, when that IoU is at least the threshold."""
    if not thresholds:
        raise ValueError('match_counts needs at least one IoU threshold')
    t_min = min(thresholds)
    ranked = []                      # per annotation: (-IoU, prediction index) of the candidates, best first
    for g in gts:
        cands = []
        for i, p in enumerate(preds):
            v = iou(g, p)
            if v >= t_min:
                cands.append((-v, i))
        cands.sort()
        ranked.append(cands)
    counts = []
    for t in thresholds:
        used, n = set(), 0
        for cands in ranked:
            for neg_v, i in cands:
                if -neg_v < t:
                    break
                if i not in used:
                    used.add(i)
                    n += 1
                    break
        counts.append(n)
    return counts


def _box(value, where):
    if (not isinstance(value, (list, tuple)) or len(value) != 4 or
            not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)):
        raise ValueError(f'{where}: a box is four finite numbers [x1, y1, x2, y2], got {value!r}')
    return value


# ------------------------------------------------------------------------------- research scoring.py (as listed)
def prf(tp, fp, fn):
    p, r = tp/(tp+fp) if tp+fp else 0., tp/(tp+fn) if tp+fn else 0.
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.)


def aggregate(items):
    p, r = mean(x['precision'] for x in items), mean(x['recall'] for x in items)
    totals = {k: sum(x[k] for x in items) for k in ('tp', 'fp', 'fn')}
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.,
                micro=dict(**totals, **prf(**totals)))


def score(records, outputs):
    """records: test records with 'uid' and 'gt' ([{'label', 'hbox'}] in pixels); outputs: per record, in the same
    order, {'uid', 'predictions'} ([{'label', 'hbox'}] or invalid-geometry entries {'label', 'invalid_geometry': True}).
    Returns (summary, per-image scores); both hold class-aware scores, under 'class_aware' as the paper's harness wrote
    them."""
    if len(records) != len(outputs) or not records:
        raise ValueError(f'Incomplete scoring inputs: {len(records)} records, {len(outputs)} outputs')
    per = []
    for row, result in zip(records, outputs):
        if row['uid'] != result['uid']:
            raise ValueError(f"Prediction order/identity mismatch: record {row['uid']}, output {result['uid']}")
        gt, pred = defaultdict(list), defaultdict(list)
        for obj in row['gt']:
            gt[obj['label']].append(_box(obj['hbox'], f"{row['uid']} annotation"))
        values = result['predictions']   # release edit: was select_predictions(..., threshold, native_cap) (detectors)
        invalid_count = sum(bool(obj.get('invalid_geometry')) for obj in values)
        for obj in values:
            if obj.get('invalid_geometry'):
                continue
            if 'label' not in obj or 'hbox' not in obj:
                raise ValueError(f"{row['uid']}: a prediction without invalid_geometry needs 'label' and 'hbox': {obj!r}")
            pred[obj['label']].append(_box(obj['hbox'], f"{row['uid']} prediction"))
        n_gt = len(row['gt'])
        n_pred = sum(len(v) for v in pred.values()) + invalid_count
        tps = [0] * len(THRESHOLDS)
        for label, boxes in gt.items():      # release edit: class-aware counts from match_counts
            for k, n in enumerate(match_counts(boxes, pred.get(label, ()))):
                tps[k] += n
        item = dict(uid=row['uid'], invalid_geometry_outputs=invalid_count, scores={})
        for key, tp in zip(THR_KEYS, tps):
            item['scores'][key] = dict(class_aware=dict(tp=tp, fp=n_pred-tp, fn=n_gt-tp, **prf(tp, n_pred-tp, n_gt-tp)))
        per.append(item)
    scores = {t: aggregate([x['scores'][t]['class_aware'] for x in per]) for t in THR_KEYS}
    scores['mean_f1_50_95'] = mean(v['f1'] for v in scores.values())
    return dict(records=len(records), scores=dict(class_aware=scores),
                invalid_geometry_outputs=sum(x['invalid_geometry_outputs'] for x in per)), per


# ---------------------------------------------------------------------------- research bootstrap_se.py (as listed)
def arrays(records, per, outputs):
    """Per-image class-aware precision and recall at every IoU threshold, and boxes for absent categories."""
    if not (len(records) == len(per) == len(outputs)):
        raise ValueError(f'{len(records)} records, {len(per)} per-image scores, {len(outputs)} outputs')
    for x in per:
        if tuple(x['scores']) != THR_KEYS:
            raise ValueError(f"{x['uid']}: per-image score keys {list(x['scores'])}, expected {list(THR_KEYS)}")
    P = np.array([[x["scores"][k]["class_aware"]["precision"] for k in THR_KEYS] for x in per])
    Rc = np.array([[x["scores"][k]["class_aware"]["recall"] for k in THR_KEYS] for x in per])
    A = []
    for rec, out in zip(records, outputs):
        present = {g["label"] for g in rec["gt"]}
        A.append(sum(1 for p in out["predictions"] if "hbox" in p and p.get("label") not in present))
    return P, Rc, np.asarray(A, dtype=float)


def metrics(P, Rc, A, idx=None):
    if idx is not None:
        P, Rc, A = P[idx], Rc[idx], A[idx]
    p, r = P.mean(axis=-2), Rc.mean(axis=-2)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    i50, i75 = THR_KEYS.index("0.5"), THR_KEYS.index("0.75")
    return dict(f1_50=100 * f1[..., i50], f1_75=100 * f1[..., i75], mf1=100 * f1.mean(axis=-1), abs=A.mean(axis=-1))


def resamples(n, B, seed):
    """The B bootstrap resamples of n test images (indices), as bootstrap() and paired_bootstrap() draw them."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def bootstrap(P, Rc, A, B, seed):
    """{metric: [point value, SD over B resamples]} (points; abs: boxes per image on absent categories)."""
    idx = resamples(len(P), B, seed)
    point = metrics(P, Rc, A)
    boot = metrics(P, Rc, A, idx)
    return {k: [round(float(point[k]), 4), round(float(boot[k].std(ddof=1)), 4)] for k in point}


# ------------------------------------------------------------------------- research paired_vs_sfid.py (main, as listed)
def paired_bootstrap(a, b, B, seed, names=("f1_50", "f1_75", "mf1")):
    """System a minus system b on the same test images, a and b each (P, Rc, A) of arrays(): per metric
    [difference, SD, 2.5th percentile, 97.5th percentile, share of resamples with a ahead], every resample applied to
    both systems."""
    if len(a[0]) != len(b[0]):
        raise ValueError(f'paired bootstrap needs the same images: {len(a[0])} and {len(b[0])}')
    idx = resamples(len(a[0]), B, seed)
    pa, pb = metrics(*a), metrics(*b)
    ba, bb = metrics(*a, idx), metrics(*b, idx)
    out = {}
    for m in names:
        d = ba[m] - bb[m]
        out[m] = [round(float(pa[m] - pb[m]), 4), round(float(d.std(ddof=1)), 4),
                  round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4),
                  round(float((d > 0).mean()), 4)]
    return out
