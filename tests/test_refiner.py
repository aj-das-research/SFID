"""CPU tests of the pixel refiner's geometry and model (sfid/refiner.py). New tests of the release."""
import torch

from sfid import refiner as P


def test_crop_windows():
    win, side = P.crop_windows(torch.tensor([[10.0, 10.0, 20.0, 30.0], [100.0, 100.0, 104.0, 102.0]]))
    assert side.tolist() == [40.0, 32.0], 'twice the longer side, at least S_MIN = 32 px'
    assert win.tolist() == [[-5.0, 0.0, 35.0, 40.0], [86.0, 85.0, 118.0, 117.0]], 'square, centred on the box'


def test_edges_round_trip():
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(50, 2, generator=g) * 500
    wh = 2 + torch.rand(50, 2, generator=g) * 120
    boxes = torch.cat([xy, xy + wh], dim=1)
    win, _ = P.crop_windows(boxes)
    e = P.edges_of(boxes, win)
    assert bool(((e > 0) & (e <= 0.5 + 1e-6)).all()), 'a box lies inside its crop, at most half way to the border'
    assert torch.allclose(P.boxes_of(e, win), boxes, atol=1e-3)


def test_geometry_features():
    boxes = torch.tensor([[0.0, 0.0, 20.0, 10.0]])
    win, side = P.crop_windows(boxes)
    g = P.geometry(boxes, side)
    assert torch.allclose(g, torch.tensor([[0.5, 0.25, torch.log(torch.tensor(40.0 / 32.0)).item(),
                                            torch.log(torch.tensor(2.0)).item()]]))


def test_cut_normalizes_and_zero_pads():
    img = torch.full((3, 64, 64), 128.0)
    crops = P.cut(img, torch.tensor([[16.0, 16.0, 48.0, 48.0]]))
    assert crops.shape == (1, 3, P.R, P.R)
    want = (128.0 - P.MEAN) / P.STD
    assert torch.allclose(crops[0, :, 40, 40], want.view(3), atol=1e-4), 'inside the image: ImageNet-normalized pixels'
    crops = P.cut(img, torch.tensor([[-200.0, -200.0, -100.0, -100.0]]))
    assert torch.allclose(crops[0, :, 64, 64], ((0.0 - P.MEAN) / P.STD).view(3), atol=1e-4), 'outside: zero pixels'


def test_model_and_refine_shapes():
    torch.manual_seed(0)
    model = P.PixRef(5, depth=18).eval()
    img = torch.rand(3, 96, 128) * 255
    boxes = torch.tensor([[10.0, 12.0, 40.0, 30.0], [60.0, 20.0, 70.0, 26.0]])
    with torch.no_grad():
        out = model(P.cut(img, P.crop_windows(boxes)[0]), torch.tensor([0, 3]), P.geometry(boxes, P.crop_windows(boxes)[1]))
        assert out['box_logits'].shape == (2, 4, P.BINS + 1) and out['score_logit'].shape == (2,)
        assert bool(((out['edges'] >= 0) & (out['edges'] <= 1)).all()), 'edges are expectations over [0, 1]'
        ref, score = P.refine(model, img, boxes, torch.tensor([0, 3]))
    assert ref.shape == (2, 4) and score.shape == (2,) and bool(((score > 0) & (score < 1)).all())


def test_released_refiner_size():
    """The released refiner (38 categories, ResNet-18) has the paper's 30,604,805 parameters."""
    n = sum(p.numel() for p in P.PixRef(38, depth=18).parameters())
    assert n == 30_604_805, n


def test_dfl_prefers_the_bracketing_bins():
    t = torch.tensor([[0.3, 0.3, 0.3, 0.3]])
    k = int(0.3 * P.BINS)
    sharp = torch.full((1, 4, P.BINS + 1), -20.0)
    sharp[..., k] = 0.0
    sharp[..., k + 1] = 0.0
    flat = torch.zeros(1, 4, P.BINS + 1)
    assert P.dfl_loss(sharp, t).item() < P.dfl_loss(flat, t).item()
