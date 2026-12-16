# SFID release. The paper's detection metrics and bootstrap. Copied, with the edits listed, from the SFID research
# repository (its harness is adapted from mbzuai-oryx/PID @ 81dd3e89bd8f, paper_evaluation/LA-Rex-Protocol-Eval-v3,
# Apache-2.0):
#   eval/la_rex_dev/scoring.py @ 043c354  THRESHOLDS, load_upstream, prf, aggregate, score (edits: the NVIDIA scorer
#                                          comes from sfid.nvidia_files, which checks its sha256; score() takes no
#                                          detector threshold or native cap, which only the detector baselines used)
#   eval/wsp/bootstrap_se.py @ fc7f57b    arrays, metrics, bootstrap (unchanged)
# The matching itself is NVIDIA's: four functions of Embodied/evaluation/metrics/other_metric.py (NVlabs/Eagle @ 783f656),
# executed from the user's verified download; their code is not part of this repository.
"""LocateAnything's dense detection metrics, class-aware: F1 at IoU 0.50, 0.55, ..., 0.95 as the harmonic mean of the
image-averaged precision and recall; mF1 is their mean over the ten thresholds. Bootstrap SDs resample test images."""
import ast
from collections import defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np

from . import nvidia_files

THRESHOLDS = tuple(n/100 for n in range(50, 100, 5))


# ------------------------------------------------------------------------------- research scoring.py (as listed)
def load_upstream(path=None):
    path = path or nvidia_files.ensure('other_metric.py')   # release edit: verified download
    if nvidia_files.sha256_bytes(path.read_bytes()) != nvidia_files.FILES['other_metric.py'][1]:
        raise ValueError('Released scorer SHA mismatch')
    names = {'calculate_iou', 'calculate_detection_metrics', 'is_point_in_bbox', 'calculate_pointing_metrics'}
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(nodes) != len(names):
        raise ValueError('Missing upstream functions')
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    # Memoization changes no arithmetic or match order; clear between images.
    cached = lru_cache(maxsize=1000000)(namespace['calculate_iou'])
    namespace['calculate_iou'] = lambda a, b: cached(tuple(a), tuple(b))
    return namespace, cached


def prf(tp, fp, fn):
    p, r = tp/(tp+fp) if tp+fp else 0., tp/(tp+fn) if tp+fn else 0.
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.)


def aggregate(items):
    p, r = mean(x['precision'] for x in items), mean(x['recall'] for x in items)
    totals = {k: sum(x[k] for x in items) for k in ('tp', 'fp', 'fn')}
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.,
                micro=dict(**totals, **prf(**totals)))


def score(records, outputs, kind='boxes', upstream=None):
    """records: test records with 'uid' and 'gt' ([{'label', 'hbox'}]); outputs: per record {'uid', 'predictions'}
    ([{'label', 'hbox'}] or invalid predictions). Returns (summary, per-image scores)."""
    if len(records) != len(outputs) or not records:
        raise ValueError('Incomplete scoring inputs')
    functions, cache = upstream or load_upstream()
    per = []
    for row, result in zip(records, outputs):
        if row['uid'] != result['uid']:
            raise ValueError('Prediction order/identity mismatch')
        gt, pred = defaultdict(list), defaultdict(list)
        for obj in row['gt']:
            gt[obj['label']].append(obj['hbox'])
        values = result['predictions']   # release edit: was select_predictions(..., threshold, native_cap) (detectors)
        invalid_count=sum(bool(obj.get('invalid_geometry')) for obj in values)
        for obj in values:
            if obj.get('invalid_geometry'): continue
            pred[obj['label']].append(obj['hbox' if kind == 'boxes' else 'point'])
        item = dict(uid=row['uid'], invalid_geometry_outputs=invalid_count, scores={})
        for t in (THRESHOLDS if kind == 'boxes' else (None,)):
            if kind == 'boxes':
                r, p, ngt, npr = functions['calculate_detection_metrics'](gt, pred, t)
                npr+=invalid_count
                matches = sum(round(functions['calculate_detection_metrics']({c: b}, {c: pred[c]}, t)[0]*len(b))
                              for c, b in gt.items())
                released_tp = round(r*ngt)
                item['scores'][str(t)] = dict(
                    released=dict(tp=released_tp, fp=npr-released_tp, fn=ngt-released_tp, **prf(released_tp,npr-released_tp,ngt-released_tp)),
                    class_aware=dict(tp=matches, fp=npr-matches, fn=ngt-matches, **prf(matches, npr-matches, ngt-matches)))
            else:
                r, p, ngt, npr = functions['calculate_pointing_metrics'](gt, pred)
                npr+=invalid_count
                tp = round(r*ngt)
                item['scores']['point'] = dict(released=dict(tp=tp, fp=npr-tp, fn=ngt-tp, **prf(tp,npr-tp,ngt-tp)))
        per.append(item)
        cache.cache_clear()
    modes = ('released', 'class_aware') if kind == 'boxes' else ('released',)
    scores = {}
    for mode in modes:
        scores[mode] = {t: aggregate([x['scores'][t][mode] for x in per]) for t in per[0]['scores']}
        if kind == 'boxes':
            scores[mode]['mean_f1_50_95'] = mean(v['f1'] for v in scores[mode].values())
    return dict(records=len(records), scores=scores,
                invalid_geometry_outputs=sum(x['invalid_geometry_outputs'] for x in per)), per


# ---------------------------------------------------------------------------- research bootstrap_se.py (unchanged)
THR_KEYS = None  # filled from the scorer's per-image keys


def arrays(records, per, outputs):
    """Per-image class-aware precision and recall at every IoU threshold, and boxes for absent categories."""
    global THR_KEYS
    keys = sorted((k for k in per[0]["scores"]), key=float)
    THR_KEYS = keys
    P = np.array([[x["scores"][k]["class_aware"]["precision"] for k in keys] for x in per])
    Rc = np.array([[x["scores"][k]["class_aware"]["recall"] for k in keys] for x in per])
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


def bootstrap(P, Rc, A, B, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(P), size=(B, len(P)))
    point = metrics(P, Rc, A)
    boot = metrics(P, Rc, A, idx)
    return {k: [round(float(point[k]), 4), round(float(boot[k].std(ddof=1)), 4)] for k in point}
