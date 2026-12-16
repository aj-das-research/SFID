"""CPU tests of SFID's refinement items and selection (sfid/selection.py). New tests of the release."""
import math

import pytest

from sfid import selection as SP


def test_iou_and_iomin():
    a, b = [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 20.0]
    assert abs(SP.iou(a, b) - 0.5) < 1e-12
    assert abs(SP.iomin(a, b) - 1.0) < 1e-12, 'the smaller box lies inside the larger one'
    assert SP.iou(a, [20.0, 20.0, 30.0, 30.0]) == 0.0 and SP.iomin(a, [20.0, 20.0, 30.0, 30.0]) == 0.0
    assert SP.iomin(a, [5.0, 5.0, 5.0, 9.0]) == 0.0, 'a zero-area box covers nothing'


def test_answer_bins():
    assert SP.answer('car', [8, 16, 24, 32], 80, 160) == '<ref>car</ref><box><100><100><300><200></box>'
    assert SP.answer('car', [-3, -1, 900, 170], 80, 160) == '<ref>car</ref><box><0><0><1000><1000></box>', 'clamped'


def cand(label, box, conf):
    return dict(label=label, box=box, conf_o2m=conf)


def test_items_gate_score_and_prediction():
    cands = [cand('car', [10.0, 10.0, 40.0, 30.0], 0.81),        # longer side 30 < 128: refined
             cand('car', [0.0, 0.0, 200.0, 50.0], 0.64),         # longer side 200 >= 128: keeps the corrected box
             cand('ship', [0.0, 0.0, 127.9, 10.0], 0.25)]        # just below the gate: refined
    box_ref = [[11.0, 11.0, 39.0, 29.0], [5.0, 5.0, 190.0, 45.0], [1.0, 1.0, 120.0, 9.0]]
    p_ref = [0.64, 0.81, 0.0]
    its = SP.items(cands, box_ref, p_ref, 800, 600, 0.5, 128)
    assert [it['refined'] for it in its] == [True, False, True]
    assert its[0]['box'] == box_ref[0] and its[1]['box'] == cands[1]['box']
    assert abs(its[0]['score'] - math.sqrt(0.81 * 0.64)) < 1e-12 and abs(its[1]['score'] - math.sqrt(0.64 * 0.81)) < 1e-12
    assert abs(its[2]['score'] - math.sqrt(0.25 * 1e-6)) < 1e-15, 'a zero quality score is floored at 1e-6'
    assert its[0]['pred'] == dict(hbox=box_ref[0], label='car'), 'a refined box is output in pixels'
    assert its[1]['pred'] is None and its[1]['answer'] == SP.answer('car', cands[1]['box'], 800, 600)
    q = SP.items(cands, box_ref, p_ref, 800, 600, 0.5, 128, quantize_refined=True)
    assert q[0]['pred'] is None and q[0]['answer'] == SP.answer('car', box_ref[0], 800, 600)


def test_items_rejects_bad_inputs():
    with pytest.raises(ValueError):
        SP.items([cand('car', [0, 0, 1, 1], 0.5)], [], [], 10, 10, 0.5, 128)
    with pytest.raises(FloatingPointError):
        SP.items([cand('car', [0, 0, 1, 1], 0.5)], [[0, 0, 1, 1]], [float('nan')], 10, 10, 0.5, 128)


def item(label, box, score):
    return dict(label=label, box=box, score=score)


def test_select_containment_threshold_and_order():
    its = [item('car', [0, 0, 10, 10], 0.9),          # A: kept and output
           item('car', [2, 2, 8, 8], 0.5),            # B: inside A (covered share 1 >= 0.6): dropped
           item('ship', [2, 2, 8, 8], 0.5),           # another category: kept
           item('car', [5, 0, 15, 10], 0.45),         # E: half of it overlaps A (covered share 0.5 < 0.6): kept
           item('car', [50, 50, 60, 60], 0.3),        # C: kept for suppression, below tau_final: not output
           item('car', [51, 51, 59, 59], 0.2)]        # D: inside C: dropped by a box that is itself not output
    out = SP.select(its, None, 0.6, 0.4)
    assert [(it['label'], it['score']) for it in out] == [('car', 0.9), ('ship', 0.5), ('car', 0.45)]
    out = SP.select(its, 0.5, None, 0.0)              # IoU filter only: B (IoU 0.36) and E (1/3) kept, D (0.64) dropped
    assert [it['box'] for it in out] == [[0, 0, 10, 10], [2, 2, 8, 8], [2, 2, 8, 8], [5, 0, 15, 10], [50, 50, 60, 60]]
    ties = [item('car', [0, 0, 1, 1], 0.5), item('car', [5, 5, 6, 6], 0.5), item('car', [9, 9, 10, 10], 0.5)]
    assert [it['box'] for it in SP.select(ties, None, 0.6, 0.0)] == [it['box'] for it in ties], 'stable for ties'


def test_refine_raises_for_unknown_categories():
    with pytest.raises(KeyError, match='refine=False'):
        SP.refine(None, {('DIOR', 'ship'): 0}, 'DIOR', None, [cand('vehicle', [0, 0, 1, 1], 0.5)])
    assert SP.refine(None, {}, 'DIOR', None, []) == ([], [])
