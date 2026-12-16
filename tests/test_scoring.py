"""CPU tests of the paper's metric and bootstrap (sfid/scoring.py). New tests of the release. They pin the matching
rule (order, ties, threshold), the per-image rates and their edge cases, which the SFID research repository checked
against the scorer of the paper's harness (eval/release/check_scoring.py on every system of Tables 1 and 5;
eval/release/fuzz_parser_scoring.py on random test sets)."""
import numpy as np
import pytest

from sfid import scoring as S


def records():
    return [dict(uid='T:1', gt=[dict(label='vehicle', hbox=[0, 0, 10, 10]), dict(label='vehicle', hbox=[20, 20, 30, 30])]),
            dict(uid='T:2', gt=[dict(label='storagetank', hbox=[50, 50, 90, 90])])]


def outputs_of(recs):
    return [dict(uid=r['uid'], predictions=[dict(label=g['label'], hbox=g['hbox']) for g in r['gt']]) for r in recs]


# --------------------------------------------------------------------------------------------- iou, match_counts
def test_iou():
    assert S.iou([0, 0, 10, 10], [0, 0, 10, 5]) == 0.5 and S.iou([0, 0, 10, 10], [2, 2, 8, 8]) == 0.36
    assert S.iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0, 'touching boxes do not overlap (continuous coordinates)'
    assert S.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0 and S.iou([0, 0, 10, 0], [0, 0, 10, 0]) == 0.0, 'no union'
    assert S.iou([10, 10, 0, 0], [0, 0, 10, 10]) == 0.0
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = rng.uniform(0, 50, 4).tolist(), rng.uniform(0, 50, 4).tolist()
        assert S.iou(a, b) == S.iou(b, a)


def test_threshold_is_inclusive():
    g = [[0, 0, 10, 10]]
    assert S.match_counts(g, [[0, 0, 10, 5]], (0.5, 0.55)) == [1, 0], 'IoU exactly 0.5 matches at 0.5'
    assert S.match_counts(g, [[0, 0, 10, 7.5]], (0.75,)) == [1]


def test_one_to_one():
    g = [0, 0, 10, 10]
    assert S.match_counts([g, g], [g], (0.5,)) == [1], 'one prediction matches one annotation'
    assert S.match_counts([g], [g, g, g], (0.5,)) == [1], 'duplicates match nothing more'
    assert S.match_counts([g], [], (0.5,)) == [0] and S.match_counts([], [g], (0.5,)) == [0]


def test_annotations_in_order_take_the_best_free_prediction_earliest_on_ties():
    g1, g2 = [0, 0, 10, 10], [0, -2, 10, 8]
    p1, p2 = [0, 0, 10, 8], [0, 2, 10, 10]        # IoU: g1-p1 0.8, g1-p2 0.8, g2-p1 0.8, g2-p2 0.5
    # g1 takes p1 (the earlier of two equal IoUs); g2 is left with p2 at 0.5, which matches at 0.5 but not at 0.55
    assert S.match_counts([g1, g2], [p1, p2], (0.5, 0.55)) == [2, 1]
    assert S.match_counts([g1, g2], [p2, p1], (0.5, 0.55)) == [2, 2], 'with p2 first, g1 takes p2 and g2 takes p1'
    # the annotations' order decides: g1 takes p1 (its best, IoU 0.6) although p1 overlaps g2 at 0.91, and g2 is left
    # with p2 (IoU 0.21); in the other annotation order g2 takes p1 and g1 takes p2 (IoU 0.55)
    g1, g2, p1, p2 = [0, 0, 10, 10], [0, 0, 10, 6.6], [0, 0, 10, 6], [0, 4.5, 10, 10]
    assert S.match_counts([g1, g2], [p1, p2], (0.5,)) == [1] and S.match_counts([g2, g1], [p1, p2], (0.5,)) == [2]


@pytest.mark.parametrize('G, P, t, n', [
    # cases where other greedy rules give other counts (each count observed with the paper's harness)
    ([[0, 10, 10, 30], [30, 30, 50, 40], [0, 10, 20, 20], [10, 20, 20, 40], [0, 20, 20, 40]],
     [[0, 10, 20, 30], [10, 30, 20, 40], [0, 0, 10, 30], [0, 20, 30, 50], [-10, 20, 20, 30]], 0.5, 3),
    ([[10, 10, 30, 20], [30, 10, 40, 30], [10, 10, 20, 30], [30, 10, 40, 30]],
     [[20, 20, 50, 30], [0, 10, 40, 20], [10, 10, 20, 20]], 0.5, 2),
    ([[25, 35, 45, 55], [15, 20, 30, 35], [20, 10, 30, 25], [20, 5, 25, 20], [5, 20, 30, 35], [35, 25, 50, 50]],
     [[30, 25, 55, 55], [40, 25, 45, 50], [20, 10, 25, 30], [20, 5, 25, 15], [5, 20, 35, 40], [5, 20, 30, 30],
      [5, 20, 30, 35], [20, 10, 30, 20]], 0.6, 4),
    ([[5, 10, 25, 25], [30, 20, 50, 30], [25, 5, 30, 10], [25, 30, 40, 50], [0, 10, 25, 30]],
     [[5, 10, 25, 25], [5, 10, 20, 25], [0, 15, 30, 20], [30, 25, 35, 55], [20, 25, 35, 50], [20, 25, 40, 50],
      [35, 20, 50, 35], [25, 0, 30, 10]], 0.5, 4),
    ([[8, 26, 12, 42]] * 4, [[8, 28, 12, 42], [8, 28, 12, 42], [8, 26, 10, 42], [8, 26, 14, 42], [8, 26, 14, 42],
                             [6, 26, 10, 40], [8, 26, 10, 42], [6, 26, 10, 40]], 0.85, 2),
])
def test_greedy_rule_on_cases_that_separate_rules(G, P, t, n):
    assert S.match_counts(G, P, (t,)) == [n]


# ------------------------------------------------------------------------------------------------------ score()
def test_scores_of_perfect_and_imperfect_predictions():
    recs = records()
    summary, per = S.score(recs, outputs_of(recs))
    ca = summary['scores']['class_aware']
    assert all(ca[k]['f1'] == 1.0 for k in S.THR_KEYS) and ca['mean_f1_50_95'] == 1.0
    assert list(ca) == list(S.THR_KEYS) + ['mean_f1_50_95'] and S.THR_KEYS[0] == '0.5' and S.THR_KEYS[-1] == '0.95'
    extra = [dict(uid='T:1', predictions=outputs_of(recs)[0]['predictions'] + [dict(label='vehicle', hbox=[60, 60, 70, 70])]),
             dict(uid='T:2', predictions=[dict(label='vehicle', hbox=[50, 50, 90, 90])])]   # right box, wrong category
    summary, per = S.score(recs, extra)
    s = summary['scores']['class_aware']['0.5']
    # image 1: precision 2/3, recall 1; image 2: precision 0, recall 0 -> image-averaged P 1/3, R 1/2
    assert abs(s['precision'] - 1 / 3) < 1e-12 and abs(s['recall'] - 0.5) < 1e-12
    assert abs(s['f1'] - 2 * (1 / 3) * 0.5 / (1 / 3 + 0.5)) < 1e-12
    assert s['micro'] == dict(tp=2, fp=2, fn=1, **S.prf(2, 2, 1))
    assert per[1]['scores']['0.5']['class_aware'] == dict(tp=0, fp=1, fn=1, precision=0.0, recall=0.0, f1=0.0)


def test_invalid_geometry_and_absent_categories_are_false_positives():
    recs = [dict(uid='a', gt=[dict(label='ship', hbox=[0, 0, 10, 10])])]
    preds = [dict(label='ship', hbox=[0, 0, 10, 10]), dict(label='plane', hbox=[0, 0, 10, 10]),
             dict(label='ship', invalid_geometry=True, raw_geometry='[2, 6, 8, 4]')]
    summary, per = S.score(recs, [dict(uid='a', predictions=preds)])
    assert per[0]['scores']['0.5']['class_aware'] == dict(tp=1, fp=2, fn=0, **S.prf(1, 2, 0))
    assert summary['invalid_geometry_outputs'] == 1 and per[0]['invalid_geometry_outputs'] == 1


def test_empty_images():
    recs = [dict(uid='e', gt=[]), dict(uid='f', gt=[])]
    _, per = S.score(recs, [dict(uid='e', predictions=[]), dict(uid='f', predictions=[dict(label='x', hbox=[0, 0, 1, 1])])])
    for x, fp in zip(per, (0, 1)):
        assert x['scores']['0.5']['class_aware'] == dict(tp=0, fp=fp, fn=0, precision=0.0, recall=0.0, f1=0.0)


def test_inputs_are_checked():
    recs = records()
    outs = outputs_of(recs)
    with pytest.raises(ValueError, match='Incomplete'):
        S.score(recs, outs[:1])
    with pytest.raises(ValueError, match='identity'):
        S.score(recs, outs[::-1])
    for bad in ([0, 0, 10], [0, 0, 10, float('nan')], [0, 0, 10, True], None):
        with pytest.raises(ValueError, match='four finite numbers'):
            S.score(recs[:1], [dict(uid='T:1', predictions=[dict(label='vehicle', hbox=bad)])])
    with pytest.raises(ValueError, match="needs 'label' and 'hbox'"):
        S.score(recs[:1], [dict(uid='T:1', predictions=[dict(label='vehicle', point=[1, 2])])])


# ------------------------------------------------------------------------------------------------ the bootstrap
def test_bootstrap_point_estimate_and_spread():
    recs = records()
    outs = outputs_of(recs)
    summary, per = S.score(recs, outs)
    P, Rc, A = S.arrays(recs, per, outs)
    assert P.shape == (2, 10) and A.tolist() == [0.0, 0.0]
    b = S.bootstrap(P, Rc, A, B=200, seed=0)
    assert b['f1_50'] == [100.0, 0.0] and b['mf1'] == [100.0, 0.0], 'identical images: no spread'
    outs[1]['predictions'] = []
    summary, per = S.score(recs, outs)
    P, Rc, A = S.arrays(recs, per, outs)
    b = S.bootstrap(P, Rc, A, B=500, seed=0)
    assert abs(b['f1_50'][0] - 100 * summary['scores']['class_aware']['0.5']['f1']) < 1e-3
    assert b['f1_50'][1] > 0
    idx = np.random.default_rng(0).integers(0, 2, size=(500, 2))
    assert (S.resamples(2, 500, 0) == idx).all()
    assert abs(float(S.metrics(P, Rc, A, idx)['f1_50'].std(ddof=1)) - b['f1_50'][1]) < 1e-3, 'seeded resamples'


def test_absent_category_boxes_per_image():
    recs = records()
    outs = outputs_of(recs)
    outs[1]['predictions'].append(dict(label='vehicle', hbox=[0, 0, 5, 5]))
    outs[1]['predictions'].append(dict(label='vehicle', invalid_geometry=True, raw_geometry='[]'))
    _, per = S.score(recs, outs)
    assert S.arrays(recs, per, outs)[2].tolist() == [0.0, 1.0], 'boxes only, invalid entries not counted'


def test_paired_bootstrap():
    recs = [dict(r, uid=f'T:{k}') for k, r in enumerate(records() * 3)]
    good = outputs_of(recs)
    worse = [dict(o, predictions=o['predictions'][:1]) for o in good]
    arr_good = S.arrays(recs, S.score(recs, good)[1], good)
    arr_worse = S.arrays(recs, S.score(recs, worse)[1], worse)
    same = S.paired_bootstrap(arr_good, arr_good, B=300, seed=0)
    assert all(v == [0.0, 0.0, 0.0, 0.0, 0.0] for v in same.values()), 'a system against itself'
    d = S.paired_bootstrap(arr_good, arr_worse, B=300, seed=0)
    pg, pw = S.metrics(*arr_good), S.metrics(*arr_worse)
    assert d['f1_50'][0] == round(float(pg['f1_50'] - pw['f1_50']), 4) > 0
    idx = S.resamples(len(recs), 300, 0)
    diff = S.metrics(*arr_good, idx)['mf1'] - S.metrics(*arr_worse, idx)['mf1']
    assert d['mf1'] == [round(float(pg['mf1'] - pw['mf1']), 4), round(float(diff.std(ddof=1)), 4),
                        round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4),
                        round(float((diff > 0).mean()), 4)], 'same resamples for both systems'
    with pytest.raises(ValueError, match='same images'):
        S.paired_bootstrap(arr_good, tuple(x[:2] for x in arr_worse), B=10, seed=0)
