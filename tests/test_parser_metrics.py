"""CPU tests of LocateAnything's native parser (sfid/la_parser.py) and of the paper's metrics (sfid/metrics.py).
Both execute functions of NVIDIA's pinned files, which sfid.nvidia_files downloads on first use (or which
scripts/fetch_nvidia_files.py caches beforehand). New tests of the release."""
import numpy as np

from sfid import la_parser as L
from sfid import metrics as M

SPECS = [dict(canonical='vehicle', prompt='vehicle'), dict(canonical='storagetank', prompt='storage tank')]


def test_native_parse_of_box_answers():
    preds, errors = L.la_native('<box><100><200><300><400></box>', SPECS, (800, 600), 'boxes', 'vehicle')
    assert preds == [dict(label='vehicle', hbox=[80.0, 120.0, 240.0, 240.0])] and errors == []
    preds, errors = L.la_native('<ref>storage tank</ref><box><0><0><1000><1000></box>', SPECS, (800, 600), 'boxes')
    assert preds == [dict(label='storagetank', hbox=[0.0, 0.0, 799.0, 599.0])], 'clamped to the last pixel'
    preds, errors = L.la_native('<box>None</box>', SPECS, (800, 600), 'boxes', 'vehicle')
    assert preds == [] and errors == []


def test_native_parse_keeps_invalid_geometry_as_a_false_positive():
    preds, errors = L.la_native('<box><100><200><100><400></box>', SPECS, (800, 600), 'boxes', 'vehicle')
    assert len(preds) == 1 and preds[0]['invalid_geometry'] and 'hbox' not in preds[0]
    assert errors == ['invalid_geometry_after_native_parsing']
    preds, errors = L.la_native('<ref>plane</ref><box><1><2><3><4></box>', SPECS, (800, 600), 'boxes')
    assert preds[0]['label'] == '__unmapped__' and 'unknown_or_wrong_label' in errors


def records():
    return [dict(uid='T:1', gt=[dict(label='vehicle', hbox=[0, 0, 10, 10]), dict(label='vehicle', hbox=[20, 20, 30, 30])]),
            dict(uid='T:2', gt=[dict(label='storagetank', hbox=[50, 50, 90, 90])])]


def test_scores_of_perfect_and_imperfect_predictions():
    up = M.load_upstream()
    recs = records()
    perfect = [dict(uid=r['uid'], predictions=[dict(label=g['label'], hbox=g['hbox']) for g in r['gt']]) for r in recs]
    summary, per = M.score(recs, perfect, upstream=up)
    ca = summary['scores']['class_aware']
    assert all(abs(ca[str(t)]['f1'] - 1.0) < 1e-12 for t in M.THRESHOLDS) and abs(ca['mean_f1_50_95'] - 1.0) < 1e-12
    extra = [dict(uid='T:1', predictions=perfect[0]['predictions'] + [dict(label='vehicle', hbox=[60, 60, 70, 70])]),
             dict(uid='T:2', predictions=[dict(label='vehicle', hbox=[50, 50, 90, 90])])]   # right box, wrong category
    summary, per = M.score(recs, extra, upstream=up)
    s = summary['scores']['class_aware']['0.5']
    # image 1: precision 2/3, recall 1; image 2: precision 0, recall 0 -> image-averaged P 1/3, R 1/2
    assert abs(s['precision'] - 1 / 3) < 1e-12 and abs(s['recall'] - 0.5) < 1e-12
    assert abs(s['f1'] - 2 * (1 / 3) * 0.5 / (1 / 3 + 0.5)) < 1e-12


def test_bootstrap_point_estimate_and_spread():
    up = M.load_upstream()
    recs = records()
    outs = [dict(uid=r['uid'], predictions=[dict(label=g['label'], hbox=g['hbox']) for g in r['gt']]) for r in recs]
    summary, per = M.score(recs, outs, upstream=up)
    P, Rc, A = M.arrays(recs, per, outs)
    assert P.shape == (2, 10) and A.tolist() == [0.0, 0.0]
    b = M.bootstrap(P, Rc, A, B=200, seed=0)
    assert b['f1_50'] == [100.0, 0.0] and b['mf1'] == [100.0, 0.0], 'identical images: no spread'
    outs[1]['predictions'] = []
    summary, per = M.score(recs, outs, upstream=up)
    P, Rc, A = M.arrays(recs, per, outs)
    b = M.bootstrap(P, Rc, A, B=500, seed=0)
    assert abs(b['f1_50'][0] - 100 * summary['scores']['class_aware']['0.5']['f1']) < 1e-3
    assert b['f1_50'][1] > 0
    idx = np.random.default_rng(0).integers(0, 2, size=(500, 2))
    assert abs(float(M.metrics(P, Rc, A, idx)['f1_50'].std(ddof=1)) - b['f1_50'][1]) < 1e-3, 'seeded resamples'
