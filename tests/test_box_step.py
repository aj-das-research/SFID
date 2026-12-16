"""CPU tests of pass 2 (sfid/box_step.py): the packed attention mask and positions, the box-only geometry block, PID's
read-out with the box probability, the lane capture, and the prompt helpers. New tests of the release."""
import math

import pytest
import torch

from sfid import box_step as B

# a small stand-in vocabulary with LocateAnything's special-token roles
IDS = dict(box_start_token_id=1, box_end_token_id=2, none_token_id=3, coord_start_token_id=10, coord_end_token_id=20)


class StubTokenizer:
    def decode(self, tokens, skip_special_tokens=False):
        names = {IDS['box_start_token_id']: '<box>', IDS['box_end_token_id']: '</box>', IDS['none_token_id']: 'None'}
        return ''.join(names[t] if t in names else f'<{t - IDS["coord_start_token_id"]}>' for t in tokens)


class StubLM(torch.nn.Module):
    """base_causal_lm() needs .model and .lm_head; the head is the identity, so hidden states are the logits."""

    def __init__(self, vocab):
        super().__init__()
        self.model = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(vocab, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.eye(vocab))


class StubModel:
    def __init__(self, vocab=25):
        self.token_ids = dict(IDS)
        self.language_model = StubLM(vocab)


def stub_box_step(vocab=25):
    s = object.__new__(B.BoxStep)
    s.model, s.tokenizer = StubModel(vocab), StubTokenizer()
    s.compact_head, s._head_rows, s._lanes = False, None, None
    s.geometry_prefix_mode, s.n_future_tokens, s.mask_id = 'box_only', 6, 99
    return s


def branch(k, label='car'):
    return B.AddressedCrop(str(k), label, None, 'q')


# ----------------------------------------------------------------------------------------------- packed attention
def test_packed_mask_positions_and_indices():
    P = 4
    rows = [torch.tensor([11, 12, 13]), torch.tensor([21, 22])]
    M = 99
    geometry = torch.tensor([[13, M, M, M, M, M], [22, M, M, M, M, M]])
    ids, mask, pos, idx = B.packed_inputs(rows, geometry, P, torch.float32)
    assert ids.tolist() == [[11, 12, 13, 13, M, M, M, M, M, 21, 22, 22, M, M, M, M, M]]
    assert mask.shape == (1, 1, 17, P + 17)
    m = mask[0, 0]
    assert bool((m[:, :P] == 1).all()), 'every token sees the shared image prefix'
    seg = [(0, 3), (9, 2)]                                   # (offset, prompt length)
    for o, n in seg:
        L = n + 6
        local = m[o:o + L, P + o:P + o + L]
        for r in range(L):
            for c in range(L):
                if r < n:                                    # prompt rows: causal
                    want = 1.0 if c <= r else 0.0
                elif c == n - 1:                             # block rows never see the cached copy of the last prompt token
                    want = 0.0
                else:                                        # block rows: the prompt and the whole 6-slot block
                    want = 1.0
                assert local[r, c].item() == want, (o, r, c)
        others = torch.cat([m[o:o + L, P:P + o], m[o:o + L, P + o + L:]], dim=1)
        assert bool((others == 0).all()), 'a segment attends to no other segment'
    assert pos.tolist() == [[4, 5, 6, 6, 7, 8, 9, 10, 11, 4, 5, 5, 6, 7, 8, 9, 10]], 'positions restart per segment'
    assert idx.tolist() == [[3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16]], 'the six block slots of each segment'


def test_packed_mask_causal_block():
    rows = [torch.tensor([11, 12])]
    geometry = torch.tensor([[12, 99, 99, 99, 99, 99]])
    _, mask, _, _ = B.packed_inputs(rows, geometry, 3, torch.float32, causal_attn=True)
    block = mask[0, 0, 2:8, 3 + 2:3 + 8]
    assert torch.equal(block, torch.ones(6, 6).tril()), 'causal_attn keeps the block lower-triangular'


def test_packed_inputs_rejects_bad_blocks():
    with pytest.raises(ValueError, match='repeat the final prompt token'):
        B.packed_inputs([torch.tensor([11, 12])], torch.tensor([[11, 99, 99, 99, 99, 99]]), 3, torch.float32)
    with pytest.raises(ValueError, match='six geometry inputs'):
        B.packed_inputs([torch.tensor([11, 12])], torch.tensor([[12, 99, 99]]), 3, torch.float32)


def test_box_only_geometry_inputs():
    s = stub_box_step()
    ids, att = s._prepare_geometry_inputs([branch(0), branch(1)], input_dtype=torch.long, attention_dtype=torch.long,
                                          device=torch.device('cpu'), prompt_last_ids=torch.tensor([5, 7]))
    assert ids.tolist() == [[5, 99, 99, 99, 99, 99], [7, 99, 99, 99, 99, 99]]
    assert att.tolist() == [[1] * 6, [1] * 6]
    with pytest.raises(RuntimeError, match='prompt-final token'):
        s._prepare_geometry_inputs([branch(0)], input_dtype=torch.long, attention_dtype=torch.long,
                                   device=torch.device('cpu'), prompt_last_ids=torch.tensor([5, 7]))


# ------------------------------------------------------------------------------------------- read-out and p_box
def lane_logits(peaks, n_coord=11, floor=-1000.0):
    """Coordinate logits with values at chosen bins: peaks = {bin: logit}."""
    v = torch.full((n_coord,), floor)
    for k, val in peaks.items():
        v[k] = val
    return v


def hidden_for(boxes_and_none, vocab=25):
    """hidden [N, 6, vocab]: lanes 1-4 hold coordinate logits around the given centres, lane 1 also the None logit."""
    h = torch.full((len(boxes_and_none), 6, vocab), -1000.0)
    c0 = IDS['coord_start_token_id']
    for n, (centres, none) in enumerate(boxes_and_none):
        for lane, c in enumerate(centres):
            h[n, 1 + lane, c0:c0 + 11] = lane_logits({c - 1: 1.0, c: 5.0, c + 1: 1.0, c - 2: 0.0, c + 2: 0.0})
        h[n, 1, IDS['none_token_id']] = none
    return h


def test_readout_boxes_order_and_none():
    s = stub_box_step()
    h = hidden_for([((3, 2, 7, 8), 0.0),        # a box
                    ((7, 8, 3, 2), 0.0),        # corners given swapped: sorted
                    ((3, 2, 7, 8), 6.0)])       # None logit above the best coordinate logit (5.0): empty
    res = B.geometry_from_hidden(s, h, [branch(0), branch(1), branch(2)], allow_none=True)
    assert [r['block_type'] for r in res] == ['coord_box', 'coord_box', 'empty_box']
    assert res[0]['answer'] == '<ref>car</ref><box><3><2><7><8></box>'
    assert res[1]['answer'] == '<ref>car</ref><box><3><2><7><8></box>'
    assert res[2]['answer'] == '<ref>car</ref><box>None</box>'
    for r, (lane1, none) in zip(res, ((h[0, 1], 0.0), (h[1, 1], 0.0), (h[2, 1], 6.0))):
        c0 = IDS['coord_start_token_id']
        want = 1 / (1 + math.exp(-(torch.logsumexp(lane1[c0:c0 + 11], 0).item() - none)))
        assert abs(r['p_box'] - want) < 1e-6, (r['p_box'], want)
    res = B.geometry_from_hidden(s, h, [branch(0), branch(1), branch(2)], allow_none=False)
    assert res[2]['block_type'] == 'coord_box', 'allow_none=False never answers None'


def test_readout_top5_expectation():
    """Coordinates are the softmax-weighted mean of the five best bins, rounded."""
    s = stub_box_step()
    h = hidden_for([((5, 5, 8, 8), 0.0)])                                                   # x2 = 8 stays above x1
    c0 = IDS['coord_start_token_id']
    h[0, 1, c0:c0 + 11] = lane_logits({4: 2.0, 5: 2.0, 6: 2.0, 7: 2.0, 8: 2.0})          # x1: mean 6
    res = B.geometry_from_hidden(s, h, [branch(0)], allow_none=True)
    assert res[0]['block_tokens'][1] == c0 + 6


def test_readout_reads_lanes_1_to_4_only():
    s = stub_box_step()
    h = hidden_for([((3, 2, 7, 8), 0.0)])
    base = B.geometry_from_hidden(s, h, [branch(0)], allow_none=True)
    h2 = h.clone()
    h2[0, 0] = torch.randn(h.shape[-1])
    h2[0, 5] = torch.randn(h.shape[-1])
    other = B.geometry_from_hidden(s, h2, [branch(0)], allow_none=True)
    assert base == other


def test_lane_capture():
    s = stub_box_step()
    h = hidden_for([((3, 2, 7, 8), 0.0), ((3, 3, 6, 6), 0.0)])
    with s.capture() as lanes:
        s._geometry_from_hidden(h, [branch(0), branch(1)], allow_none=True)
        got = dict(lanes)
        with pytest.raises(RuntimeError, match='decoded twice'):
            s._geometry_from_hidden(h[:1], [branch(0)], allow_none=True)
        with pytest.raises(RuntimeError, match='already open'):
            with s.capture():
                pass
    assert set(got) == {'0', '1'} and torch.equal(got['1'], h[1, 1:5])
    assert s._lanes is None, 'the capture closes'
    bad = h.clone()
    bad[0, 2, 0] = float('nan')
    with s.capture():
        with pytest.raises(FloatingPointError, match='non-finite lane states'):
            s._geometry_from_hidden(bad, [branch(0), branch(1)], allow_none=True)


# ------------------------------------------------------------------------------------------------- prompt helpers
def test_point_prompt():
    assert B.point_to_norm((400, 300), 800, 600) == (500, 500)
    assert B.point_to_norm((-5, 700), 800, 600) == (0, 1000)
    assert B.compact_round2_prompt('ship', (400, 300), 800, 600) == (
        'Locate the single ship containing point <box><500><500></box> in horizontal box format. Return None if absent.')
