# SFID release. Ported from the SFID research repository, eval/ola3/test_second_stage.py @ 5df05c5. Edits: imports point
# at sfid (sfid.address_head, sfid.verifier); the docstring no longer cites internal files; one test of the released
# parameter count is added. The tests are otherwise unchanged.
"""CPU tests of the set verifier (sfid/verifier.py): box coding, pooling coordinates, matching, pair features,
losses, gradients and permutation equivariance."""
import torch
import torch.nn as nn
from torchvision.ops import roi_align

from sfid import address_head as C
from sfid import verifier as S


def random_boxes(n, W, H, g):
    x1 = torch.rand(n, generator=g) * (W - 20)
    y1 = torch.rand(n, generator=g) * (H - 20)
    w = 2 + torch.rand(n, generator=g) * (W - x1 - 2)
    h = 2 + torch.rand(n, generator=g) * (H - y1 - 2)
    return torch.stack([x1, y1, (x1 + w).clamp(max=W), (y1 + h).clamp(max=H)], dim=-1)


def small_model(**kw):
    return S.SecondStage(vit_dim=16, llm_dim=32, d=32, bin_dim=8, hidden=32, ff=32, heads=4, **kw)


def inputs(n, seed=1, gh=6, gw=8, W=200.0, H=150.0):
    g = torch.Generator().manual_seed(seed)
    L, D = len(S.LLM_LAYERS), 32
    boxes = random_boxes(n, W, H, g)
    return dict(lanes=torch.randn(n, 4, D, generator=g), q=torch.randn(n, L * D, generator=g),
                vit_sq=torch.randn(gh * gw, 16, generator=g), img_states=torch.randn(L, (gh // 2) * (gw // 2), D, generator=g),
                boxes=boxes, scale=(gw * C.PATCH / W, gh * C.PATCH / H), W=W, H=H, grid=(gh, gw),
                mark_xy=(boxes[:, :2] + boxes[:, 2:]) / 2, mark_score=torch.rand(n, generator=g),
                p_box=torch.rand(n, generator=g), presence=torch.randn(n, generator=g), slot=torch.zeros(n),
                rows=torch.randint(0, 3, (n,), generator=g))


def run(model, x):
    vm, lm = model.maps(x['vit_sq'], x['img_states'], *x['grid'])
    return model(x['lanes'], x['q'], vm, lm, x['boxes'], x['scale'], x['W'], x['H'], x['mark_xy'], x['mark_score'],
                 x['p_box'], x['presence'], x['slot'], x['rows'])


def test_encode_decode_inverse():
    g = torch.Generator().manual_seed(0)
    W, H = 800.0, 600.0
    b, t = random_boxes(200, W, H, g), random_boxes(200, W, H, g)
    back = S.decode(b, S.encode(b, t), W, H)
    err = (back - t).abs().max().item()
    assert err < 1e-3, err


def test_decode_clips_and_orders():
    b = torch.tensor([[10.0, 10.0, 50.0, 40.0]])
    d = torch.tensor([[-100.0, -100.0, 100.0, 100.0]])
    out = S.decode(b, d, 100, 80)[0].tolist()
    assert out == [0.0, 0.0, 100.0, 80.0], out
    d = torch.tensor([[30.0, 0.0, -30.0, 0.0]])
    out = S.decode(b, d, 100, 80)[0]
    assert out[2] - out[0] >= 1.0 and out[3] > out[1], out


def test_roi_pooling_coordinates():
    """Unchanged maps(): channel 0 of the ViT map holds each patch centre's x, channel 1 its y (input pixels)."""
    gh, gw = 6, 8
    ss = S.SecondStage(vit_dim=2, llm_dim=2, d=8, bin_dim=4, hidden=8, ff=8, heads=2)
    ss.vit_norm, ss.llm_norm = nn.Identity(), nn.Identity()
    rows, cols = torch.meshgrid(torch.arange(gh, dtype=torch.float32), torch.arange(gw, dtype=torch.float32), indexing='ij')
    vit_sq = torch.stack([(cols + 0.5) * C.PATCH, (rows + 0.5) * C.PATCH], dim=-1).reshape(gh * gw, 2)
    tr, tc = torch.meshgrid(torch.arange(gh // 2, dtype=torch.float32), torch.arange(gw // 2, dtype=torch.float32), indexing='ij')
    tok = torch.stack([(tc + 0.5) * C.MERGE, (tr + 0.5) * C.MERGE], dim=-1).reshape(-1, 2)
    img_states = tok[None].expand(len(S.LLM_LAYERS), -1, -1).contiguous()
    vit_map, llm_map = ss.maps(vit_sq, img_states, gh, gw)
    box = torch.tensor([[0.0, 30.0, 20.0, 70.0, 60.0]])
    v = roi_align(vit_map, box, output_size=4, spatial_scale=1 / C.PATCH, sampling_ratio=2, aligned=True)[0]
    xs = 30.0 + (torch.arange(4) + 0.5) * 10.0
    ys = 20.0 + (torch.arange(4) + 0.5) * 10.0
    assert torch.allclose(v[0], xs[None].expand(4, -1), atol=1e-4), v[0]
    assert torch.allclose(v[1], ys[:, None].expand(-1, 4), atol=1e-4), v[1]


def test_context_boxes():
    b = torch.tensor([[40.0, 30.0, 60.0, 50.0], [0.0, 0.0, 20.0, 10.0]])
    c = S.context_boxes(b, 100, 80)
    assert c[0].tolist() == [30.0, 20.0, 70.0, 60.0], c[0]            # 2x about the centre
    assert c[1].tolist() == [0.0, 0.0, 30.0, 15.0], c[1]              # clipped at the image border


def test_pair_features():
    b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 20.0], [2.0, 2.0, 6.0, 6.0], [50.0, 50.0, 60.0, 60.0]])
    rows = torch.tensor([0, 0, 1, 0])
    p = S.pair_features(b, rows)
    assert p.shape == (4, 4, S.N_PAIR)
    assert abs(p[0, 1, 0].item() - 0.5) < 1e-6                         # IoU
    assert abs(p[0, 2, 1].item() - 1.0) < 1e-6                         # the small box lies inside: covered share 1
    assert p[0, 2, 2].item() == 0.0 and p[0, 1, 2].item() == 1.0       # same category
    assert p[0, 2, 4].item() == 0.0 and abs(p[0, 1, 3].item() - 0.5) < 1e-6
    assert p[0, 3, 0].item() == 0.0 and p[0, 3, 1].item() == 0.0       # disjoint


def test_match_many_to_one():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]])
    labels = ['car', 'ship', 'car']
    gt = torch.tensor([[0.0, 0.0, 10.0, 20.0], [52.0, 50.0, 62.0, 60.0], [0.0, 0.0, 10.0, 10.0]])
    gl = ['car', 'car', 'plane']
    iou, idx = S.match(boxes, labels, gt, gl)
    assert idx.tolist() == [0, -1, 1], idx


def test_one_to_one_duplicates_are_negative():
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]])
    boxes = torch.tensor([[0.0, 0.0, 10.0, 11.0],      # best on object 0
                          [0.0, 0.0, 10.0, 13.0],      # duplicate of object 0 (IoU 0.77)
                          [100.0, 100.0, 110.0, 112.0],  # object 1
                          [0.0, 0.0, 10.0, 10.0]])     # exact box, but another category
    labels = ['car', 'car', 'car', 'ship']
    iou, idx = S.one_to_one(boxes, labels, gt, ['car', 'car'])
    assert idx.tolist() == [0, -1, 1, -1], idx
    assert abs(iou[0].item() - 10 / 11) < 1e-6 and iou[1].item() == 0.0
    iou_m, idx_m = S.match(boxes, labels, gt, ['car', 'car'])
    assert idx_m.tolist() == [0, 0, 1, -1], idx_m                     # many-to-one keeps the duplicate


def test_forward_backward_and_init():
    torch.manual_seed(0)
    n = 9
    ss = small_model()
    x = inputs(n)
    out = run(ss, x)
    assert out['logit'].shape == (n,) and out['logit_o2m'].shape == (n,) and out['refined'].shape == (n, 4)
    assert (out['refined'] - x['boxes']).abs().max() < 1e-4                    # zero-init corrections
    gt = x['boxes'][:3].clone()
    gt[:, 2] += 0.05 * (gt[:, 2] - gt[:, 0])                                  # IoU about 0.95 with boxes 0-2
    labels = ['a' if r == 0 else 'b' for r in x['rows'].tolist()]
    t = S.image_terms(out, labels, gt, [labels[0], labels[1], labels[2]], x['W'], x['H'])
    loss, rep = S.batch_loss([t], ['DIOR'])
    loss.backward()
    missing = [k for k, p in ss.named_parameters() if p.grad is None]
    assert not missing, missing
    assert ss.pair.weight.grad.abs().sum() > 0                               # the attention bias learns
    assert rep['DIOR']['n_o2m'] >= 3 and rep['DIOR']['n_o2o'] >= 1, rep


def test_set_encoder_is_permutation_equivariant():
    torch.manual_seed(0)
    n = 11
    ss = small_model().eval()
    with torch.no_grad():
        ss.pair.weight.normal_()                                             # a non-zero bias as after training
    x = inputs(n, seed=3)
    out = run(ss, x)
    perm = torch.randperm(n)
    xp = dict(x)
    for k in ('lanes', 'q', 'boxes', 'mark_xy', 'mark_score', 'p_box', 'presence', 'slot', 'rows'):
        xp[k] = x[k][perm]
    outp = run(ss, xp)
    assert torch.allclose(outp['logit'], out['logit'][perm], atol=1e-4), (outp['logit'], out['logit'][perm])
    assert torch.allclose(outp['refined'], out['refined'][perm], atol=1e-3)


def test_batch_loss_weights_datasets_equally():
    one = lambda v, n: dict(qfl_o2o=torch.tensor(v), n_o2o=n, qfl_o2m=torch.tensor(v), n_o2m=n,
                            l1=torch.tensor(0.0), giou=torch.tensor(0.0), n_reg=0)
    # DOTAv2: two images with many positives; DIOR: one image with few. Each dataset's mean per positive is 1.0,
    # so the loss is 1.0 (o2o) + 0.5 (o2m) whatever the counts.
    loss, rep = S.batch_loss([one(100.0, 100), one(50.0, 50), one(2.0, 2)], ['DOTAv2', 'DOTAv2', 'DIOR'])
    assert abs(float(loss) - (S.W_O2O + S.W_O2M)) < 1e-6, (loss, rep)
    assert rep['DOTAv2']['n_o2o'] == 150 and rep['DIOR']['n_o2o'] == 2


def test_targets_clip_ground_truth():
    gt = torch.tensor([[-10.0, 5.0, 40.0, 30.0]])                            # extends past the left border
    boxes = torch.tensor([[0.0, 5.0, 40.0, 30.0]])
    res = dict(boxes_in=boxes, logit=torch.tensor([3.0]), logit_o2m=torch.tensor([3.0]),
               delta=torch.zeros(1, 4), refined=boxes.clone())
    t = S.image_terms(res, ['car'], gt, ['car'], 100, 80)
    assert float(t['l1']) < 1e-6 and float(t['giou']) < 1e-6, t              # the clipped target is reachable
    assert t['n_o2o'] == 1 and t['n_o2m'] == 1


def test_released_verifier_size():
    """The released verifier (default widths) has the paper's 7,078,190 parameters."""
    n = sum(p.numel() for p in S.SecondStage().parameters())
    assert n == 7_078_190, n


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print('ok', t.__name__, flush=True)
    print(f'{len(tests)} tests passed')
