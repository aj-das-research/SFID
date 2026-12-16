"""CPU tests of the benchmarks' request rule (sfid/benchmark.py). New tests of the release."""
import pytest

from sfid import benchmark as Bm

VOCAB = [dict(canonical='airplane', prompt='airplane'), dict(canonical='groundtrackfield', prompt='ground track field'),
         dict(canonical='ship', prompt='ship')]


def record(labels):
    return dict(uid='DIOR:1', suite='DIOR', class_specs=VOCAB, gt=[dict(label=l, hbox=[0, 0, 1, 1]) for l in labels])


def test_annotated_requests_present_categories_in_vocabulary_order():
    q = Bm.query_only(record(['ship', 'airplane', 'ship']), Bm.VOCABULARY['annotated'])
    assert [s['canonical'] for s in q['class_specs']] == ['airplane', 'ship'] and q['suite'] == 'DIOR'


def test_all_requests_every_category():
    q = Bm.query_only(record(['ship']), Bm.VOCABULARY['all'])
    assert q['class_specs'] == VOCAB


def test_refusals():
    with pytest.raises(ValueError):
        Bm.query_only(record(['vehicle']), 'present')            # a label outside the vocabulary
    with pytest.raises(ValueError):
        Bm.query_only(record([]), 'present')                     # no object
    with pytest.raises(ValueError):
        Bm.query_only(record(['ship']), 'some')
