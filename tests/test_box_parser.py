"""CPU tests of the grounder's answer parser (sfid/box_parser.py). New tests of the release. They pin the parser's
behaviour, including the outcomes on malformed answers, which the SFID research repository checked against the parser
of the paper's harness (eval/release/check_box_parser.py on every recorded answer; eval/release/fuzz_parser_scoring.py
on random answers)."""
import pytest

from sfid import box_parser as BP
from sfid.box_parser import la_native, parse_answer

SPECS = [dict(canonical='vehicle', prompt='vehicle'), dict(canonical='storagetank', prompt='storage tank')]
SHIP = [dict(canonical='ship', prompt='ship')]
A = '<box><100><200><300><400></box>'


def typed(groups):
    """{label: [[(type name, value), ...], ...]}: the parse with the type of every coordinate."""
    return {k: [[(type(v).__name__, v) for v in c] for c in vs] for k, vs in groups.items()}


# --------------------------------------------------------------------------------------- la_native (release uses)
def test_native_parse_of_box_answers():
    preds, errors = la_native('<box><100><200><300><400></box>', SPECS, (800, 600), 'boxes', 'vehicle')
    assert preds == [dict(label='vehicle', hbox=[80.0, 120.0, 240.0, 240.0])] and errors == []
    preds, errors = la_native('<ref>storage tank</ref><box><0><0><1000><1000></box>', SPECS, (800, 600), 'boxes')
    assert preds == [dict(label='storagetank', hbox=[0, 0, 799, 599])], 'clamped to the last pixel'
    preds, errors = la_native('<box>None</box>', SPECS, (800, 600), 'boxes', 'vehicle')
    assert preds == [] and errors == []


def test_native_parse_keeps_invalid_geometry_as_a_false_positive():
    preds, errors = la_native('<box><100><200><100><400></box>', SPECS, (800, 600), 'boxes', 'vehicle')
    assert len(preds) == 1 and preds[0]['invalid_geometry'] and 'hbox' not in preds[0]
    assert preds[0]['raw_geometry'] == '[80.0, 120.0, 80.0, 240.0]' and errors == ['invalid_geometry_after_native_parsing']
    preds, errors = la_native('<ref>plane</ref><box><1><2><3><4></box>', SPECS, (800, 600), 'boxes')
    assert preds[0]['label'] == '__unmapped__' and 'unknown_or_wrong_label' in errors


def test_native_address_label_only_when_the_answer_has_none():
    assert la_native('<box><0><0><500><500></box>', SHIP, (100, 100), 'boxes')[0] == [], 'no label repair'
    p, _ = la_native('<box><0><0><500><500></box>', SHIP, (100, 100), 'boxes', 'ship')
    assert p == [dict(label='ship', hbox=[0, 0, 50.0, 50.0])]
    p, _ = la_native('<ref>car</ref><box><0><0><500><500></box>', SHIP, (100, 100), 'boxes', 'ship')
    assert p[0]['label'] == '__unmapped__', 'an explicit wrong label is not overwritten by the address'


def test_native_collapsed_or_wrong_task_output_is_a_false_positive():
    for raw in ('<box><0><0><0><0></box>', '<box><100><100></box>'):
        p, _ = la_native('<ref>ship</ref>' + raw, SHIP, (100, 100), 'boxes')
        assert p[0]['invalid_geometry']
    p, _ = la_native('<ref>ship</ref><box><1000><1000></box>', SHIP, (100, 200), 'pointing')
    assert p == [dict(label='ship', point=[99, 199])]


def test_native_errors_of_unparsed_answers():
    assert la_native('<ref>ship</ref><box><1><2><3></box>', SHIP, (100, 100), 'boxes') == ([], ['no_native_geometry_or_null'])
    assert la_native('', SHIP, (100, 100), 'boxes') == ([], ['no_native_geometry_or_null'])
    assert la_native('<ref>ship</ref><box>None</box>', SHIP, (100, 100), 'boxes') == ([], [])


# ------------------------------------------------------------------------------------- parse_answer: coordinates
def test_bins_to_pixels_is_v_times_side_over_1000():
    # v * side / 1000, not v / 1000 * side: 7 / 1000 * 800 = 5.6000000000000005 and 21 / 1000 * 683 = 14.343000000000002
    assert parse_answer('<ref>a</ref><box><7><9><11><21></box>', 800, 683) == {'a': [[5.6, 6.147, 8.8, 14.343]]}
    assert BP.to_pixels(333, 1024) == 340.992 and BP.to_pixels(7, 800) == 5.6


def test_clamping_and_its_types():
    assert typed(parse_answer('<ref>a</ref><box><0><0><1000><1000></box>', 800, 600)) == {
        'a': [[('int', 0), ('int', 0), ('int', 799), ('int', 599)]]}, 'the 0 and side - 1 of the clamp'
    assert typed(parse_answer('<ref>a</ref><box><0><0><1000><1000></box>', 800.0, 600.0)) == {
        'a': [[('int', 0), ('int', 0), ('float', 799.0), ('float', 599.0)]]}, 'float sizes give float bounds'
    assert parse_answer('<ref>a</ref><box><1200><1500><10000><0></box>', 100, 200) == {'a': [[99, 0, 99, 199]]}
    assert parse_answer('<ref>a</ref><box><0><0><1000><1000></box>', 0, 0) == {'a': [[0, 0, 0, 0]]}
    assert typed(parse_answer('<ref>a</ref><box><999><999></box>', 1000, 1000)) == {
        'a': [[('float', 999.0), ('float', 999.0)]]}, 'a value equal to side - 1 stays the converted float'


def test_corners_are_ordered_with_min_and_max():
    assert parse_answer('<ref>a</ref><box><800><900><200><100></box>', 100, 200) == {'a': [[20.0, 20.0, 80.0, 180.0]]}
    # equal converted values: min and max return the first one, so the types follow the answer's order
    assert typed(parse_answer('<ref>a</ref><box><999><998><1000><999></box>', 1000, 1000)) == {
        'a': [[('float', 999.0), ('float', 998.0), ('float', 999.0), ('float', 999.0)]]}
    assert typed(parse_answer('<ref>a</ref><box><1000><999><999><998></box>', 1000, 1000)) == {
        'a': [[('int', 999), ('float', 998.0), ('int', 999), ('float', 999.0)]]}


def test_number_tokens():
    ok = {'100.5': 80.4, '00100': 80.0, '0100.50': 80.4, '10000': 799, '10000.0': 799, '9999.9999': 799}
    for tok, x in ok.items():
        assert parse_answer(f'<ref>a</ref><box><{tok}><200></box>', 800, 600) == {'a': [[x, 120.0]]}, tok
    for tok in ('-5', '+5', '1e2', '.5', '100.', '1.2.3', '', 'nan', '1_000', '0x10', '1,5', '1 5', '５', '10000.001',
                '10001', '99999'):
        assert parse_answer(f'<ref>a</ref><box><{tok}><200></box>', 800, 600) == {}, tok
    for tok in (' 5', '5 ', '\t5', '5\r', '\xa05', '5　'):
        assert parse_answer(f'<ref>a</ref><box><{tok}><200></box>', 800, 600) == {'a': [[4.0, 120.0]]}, repr(tok)


def test_block_contents():
    assert parse_answer('<ref>a</ref><box> <100> <200>\t<300><400> </box>', 800, 600) == {'a': [[80.0, 120.0, 240.0, 240.0]]}
    for raw in ('<ref>a</ref><box><100>,<200>,<300>,<400></box>', '<ref>a</ref><box><100>\n<200><300><400></box>',
                '<ref>a</ref><box>x<100><200><300><400></box>', '<ref>a</ref><box><100><200><300><400>None</box>',
                '<ref>a</ref><box>100,200,300,400</box>', '<ref>a</ref><box><100><200><300><400>',
                '<ref>a</ref><BOX><100><200><300><400></BOX>', '<ref>a</ref><box ><100><200><300><400></box>'):
        assert parse_answer(raw, 800, 600) == {}, raw
    for n in (1, 3, 5, 6, 8):
        assert parse_answer('<ref>a</ref><box>' + '<100>' * n + '</box>', 800, 600) == {}, n
    assert parse_answer('<ref>a</ref><box><1><2><box><3><4><5><6></box>', 1000, 1000) == {'a': [[3.0, 4.0, 5.0, 6.0]]}, \
        'a block ends at its first </box>; the innermost <box> opens it'


# ----------------------------------------------------------------------------------- parse_answer: runs and labels
def test_runs_need_blocks_right_after_the_label():
    B = '<box><10><20><30><40></box>'
    assert parse_answer(f'<ref>a</ref>{A}{B}', 800, 600) == {'a': [[80.0, 120.0, 240.0, 240.0], [8.0, 12.0, 24.0, 24.0]]}
    for gap in (' ', '\n', 'junk', '</box>'):
        assert parse_answer(f'<ref>a</ref>{A}{gap}{B}', 800, 600) == {'a': [[80.0, 120.0, 240.0, 240.0]]}, repr(gap)
        assert parse_answer(f'<ref>a</ref>{gap}{A}', 800, 600) == {}, repr(gap)
    assert parse_answer(f'{A}<ref>a</ref>{B}', 800, 600) == {'a': [[8.0, 12.0, 24.0, 24.0]]}, 'no run before a label'
    assert parse_answer(f'<ref>a</ref><box>None</box><box><1><2><3></box>{B}', 800, 600) == {'a': [[8.0, 12.0, 24.0, 24.0]]}
    assert parse_answer(f'<ref>a</ref><ref>b</ref>{A}', 800, 600) == {'b': [[80.0, 120.0, 240.0, 240.0]]}


def test_labels_are_kept_as_written():
    got = parse_answer(f'<ref> a </ref>{A}<ref>a</ref>{A}<ref>A</ref>{A}<ref>a\nb</ref>{A}<ref>a>b</ref>{A}', 800, 600)
    assert list(got) == [' a ', 'a', 'A', 'a\nb', 'a>b']
    for raw in (f'<ref></ref>{A}', f'<ref>a<b</ref>{A}', f'<REF>a</REF>{A}', f'<ref >a</ref>{A}'):
        assert parse_answer(raw, 800, 600) == {}, raw


def test_order_of_labels_points_and_boxes():
    P1, P2, B2 = '<box><1><2></box>', '<box><3><4></box>', '<box><110><210><310><410></box>'
    # within a run its points come first, then its boxes, each in answer order
    assert parse_answer(f'<ref>a</ref>{A}{P1}{B2}{P2}', 1000, 1000) == {
        'a': [[1.0, 2.0], [3.0, 4.0], [100.0, 200.0, 300.0, 400.0], [110.0, 210.0, 310.0, 410.0]]}
    # runs keep their order; a label seen before adds to its list; labels are ordered by their first kept block
    assert parse_answer(f'<ref>a</ref>{A}<ref>a</ref>{P1}', 1000, 1000) == {'a': [[100.0, 200.0, 300.0, 400.0], [1.0, 2.0]]}
    assert list(parse_answer(f'<ref>b</ref><box>None</box><ref>a</ref>{A}<ref>b</ref>{P1}', 1000, 1000)) == ['a', 'b']


def test_answers_are_strings():
    with pytest.raises(TypeError):
        parse_answer(None, 800, 600)
