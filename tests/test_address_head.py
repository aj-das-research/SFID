# SFID release. Ported from the SFID research repository, eval/ola/test_core.py @ 3a6af32 and eval/ola/test_decode.py
# @ 66bfa60. Edits: imports point at sfid; the unmerge test states the 2 x 2 merge layout directly instead of calling a
# copy of LocateAnything's patch merger; the argmax decoding test is dropped with the argmax decoder (SFID decodes with
# the posterior mean, tested below as in test_decode.py); plain asserts run under pytest.
"""CPU tests of the address head (sfid/address_head.py) and of draft decoding (sfid/decode.py)."""
import numpy as np
import torch

from sfid import address_head as C
from sfid.decode import decode_marks


def check(cond, msg, **ctx):
    if not cond:
        raise AssertionError(f'{msg} | ' + ', '.join(f'{k}={v!r}' for k, v in ctx.items()))


def test_input_size():
    for (w, h), want in (((800, 800), (812, 812)), ((1024, 1024), (1036, 1036)), ((640, 512), (644, 532))):
        got = C.input_size(w, h)
        check(got == want, 'input_size', w=w, h=h, got=got, want=want)
    got = C.input_size(4000, 3000)                       # above 6,000 patches: downscaled first
    check(got[0] % 28 == 0 and got[1] % 28 == 0 and (got[0] // 14) * (got[1] // 14) <= 6000 + 2 * (got[0] // 14 + got[1] // 14),
          'input_size large image', got=got)


def test_unmerge():
    """The vision encoder merges each 2 x 2 block of 14-px patches (row r, col c) into one token, in row-major token order,
    concatenating the four patches in the order (0, 0), (0, 1), (1, 0), (1, 1) of their offsets inside the block."""
    torch.manual_seed(0)
    gh, gw, d = 6, 8, 5
    x = torch.randn(gh, gw, d)
    merged = torch.stack([torch.cat([x[2 * r + i, 2 * c + j] for i in (0, 1) for j in (0, 1)])
                          for r in range(gh // 2) for c in range(gw // 2)])
    back = C.unmerge_patches(merged, gh, gw)
    check(torch.equal(back, x), 'unmerge_patches does not invert the 2 x 2 merge')


def test_tokens_to_squares():
    gh, gw = 4, 6
    t = torch.arange((gh // 2) * (gw // 2)).float().view(-1, 1)
    sq = C.tokens_to_squares(t, gh, gw)[..., 0]
    for r in range(gh):
        for c in range(gw):
            check(sq[r, c].item() == (r // 2) * (gw // 2) + c // 2, 'tokens_to_squares', r=r, c=c, got=sq[r, c].item())


def test_targets():
    t = C.centre_targets([[10, 20, 30, 41]], 800, 800)   # centre (20, 30.5) -> input (20.3, 30.96)
    check(t['grid'] == (58, 58) and t['count'][2, 1] == 1 and t['count'].sum() == 1, 'single box count', grid=t['grid'])
    check(tuple(t['offsets'][2, 1, 0]) == (6, 2) and t['heat'][2, 1] == 1.0, 'single box offset/heat',
          off=t['offsets'][2, 1, 0].tolist(), heat=float(t['heat'][2, 1]))
    t = C.centre_targets([[100, 100, 104, 104], [96, 96, 101, 101], [102, 95, 106, 99]], 800, 800)
    occ = np.argwhere(t['count'] > 0)
    check(t['lost'] == 1 and t['count'].max() == 2 and len(occ) == 1, 'three centres in one square', lost=t['lost'], occ=occ.tolist())
    r, c = occ[0]
    check(t['offsets'][r, c, 0, 0] <= t['offsets'][r, c, 1, 0], 'centres sorted by x', off=t['offsets'][r, c].tolist())
    check(t['objects'] == 3, 'object count of the row', objects=t['objects'])
    # two centres in the same x-bin (input x 7.4 and 7.6 -> bin 7 for both): slot order follows the y-bin, not sub-pixel x
    sx = 812 / 800
    t = C.centre_targets([[7.6 / sx - 2, 9 / sx - 2, 7.6 / sx + 2, 9 / sx + 2], [7.4 / sx - 2, 3 / sx - 2, 7.4 / sx + 2, 3 / sx + 2]],
                         800, 800)
    check(t['offsets'][0, 0].tolist() == [[7, 3], [7, 9]], 'same x-bin: lower y-bin first', off=t['offsets'][0, 0].tolist())
    try:
        C.centre_targets([[5, 5, 5, 9]], 800, 800)
        raise AssertionError('degenerate box accepted')
    except ValueError:
        pass
    t = C.centre_targets([[-20, 790, 20, 830]], 800, 800)   # visible part (0..20, 790..800): centre (10, 795)
    occ = np.argwhere(t['count'] > 0)
    check(occ.tolist() == [[57, 0]], 'clipped centre', occ=occ.tolist())


def test_head_and_loss():
    torch.manual_seed(0)
    gh, gw, B = 6, 8, 2
    for depth in (0, 2):
        head = C.OLAHead(vit_dim=12, llm_dim=16, n_layers=2, d=32, depth=depth, heads=4, mlp=64)
        vit, llm, q = torch.randn(B, gh * gw, 12), torch.randn(B, (gh // 2) * (gw // 2), 32), torch.randn(B, 32)
        f = head.squares(vit, llm, gh, gw)
        # the token-level projection equals projecting the states copied to squares
        ref = head.square_norm(head.vit_proj(head.vit_norm(vit))
                               + head.llm_proj(head.llm_norm(C.tokens_to_squares(llm, gh, gw).reshape(B, gh * gw, 32)))) \
            + C.sine_position(gh, gw, 32, vit.device)
        check(torch.allclose(f, ref, atol=1e-5), 'token-level projection differs from square-level projection', depth=depth)
        occ, cnt, off = head(f, q, gh, gw)
        check(occ.shape == (B, gh * gw) and off.shape == (B, gh * gw, C.CAP, 2, C.BINS), 'head shapes', depth=depth,
              occ=tuple(occ.shape), off=tuple(off.shape))
        heat = torch.zeros(B, gh * gw); heat[0, 5] = 1.0; heat[0, 4] = 0.6           # row 1 is an absent row
        count = torch.zeros(B, gh * gw, dtype=torch.long); count[0, 5] = 2
        offsets = torch.full((B, gh * gw, C.CAP, 2), -1, dtype=torch.long); offsets[0, 5] = torch.tensor([[3, 4], [9, 1]])
        p0 = torch.sigmoid(occ.detach())
        check(p0.mean() < 0.03 and p0.max() < 0.2, 'low-prior initialisation', depth=depth, mean_p=float(p0.mean()), max_p=float(p0.max()))
        l = C.ola_row_losses(occ, cnt, off, heat, count, offsets, [2, 0])     # row 0: two objects in one square
        # row 0: CenterNet's loss (normalised by its 1 centre square) times 1, divided by its 2 objects
        ref_occ = C._neg_loss(C._sigmoid(occ[0].detach().float().clone()), heat[0]) / 2
        check(abs(l[0][0].item() - ref_occ.item()) < 1e-5, 'occupancy of a present row', got=l[0][0].item(), ref=ref_occ.item())
        # row 1 (absent): the undivided sum of its negative terms
        p1 = torch.sigmoid(occ[1].detach()).clamp(1e-4, 1 - 1e-4)
        ref_abs = -(torch.log(1 - p1) * p1 ** 2).sum()
        check(abs(l[0][1].item() - ref_abs.item()) < 1e-4, 'occupancy of an absent row', got=l[0][1].item(), ref=ref_abs.item())
        check(l[1][1].item() == 0 and l[2][1].item() == 0, 'absent row has no count or offset loss', l=[float(x[1].detach()) for x in l])
        total = sum(x.sum() for x in l)
        check(all(bool(torch.isfinite(x).all()) for x in l), 'loss finite', depth=depth, l=[x.detach().tolist() for x in l])
        total.backward()
        check(head.vit_proj.weight.grad is not None and torch.isfinite(head.vit_proj.weight.grad).all()
              and head.llm_proj.weight.grad is not None, 'gradients', depth=depth)
        check(l[0][1].item() < 1.0, 'absent row small at initialisation', got=l[0][1].item())


def test_released_head_size():
    """The released address head (depth 2, default widths) has the paper's 6,979,002 parameters."""
    n = sum(p.numel() for p in C.OLAHead(depth=2).parameters())
    check(n == 6_979_002, 'parameter count of OLAHead(depth=2)', got=n)


def test_decode_posterior_mean():
    """Sharp offsets decode to their bin centre, flat offsets to the square's centre, second centres follow P(2) >= tau,
    positions map back through the input scale (research test_decode.py)."""
    gh, gw = 4, 4
    occ = torch.full((gh * gw,), -10.0); occ[6] = 5.0                  # square row 1, col 2
    cnt = torch.full((gh * gw,), -10.0)
    off = torch.zeros(gh * gw, C.CAP, 2, C.BINS)                       # flat everywhere
    off[6, 0, 0, 3] = 40.0; off[6, 0, 1, 7] = 40.0                     # sharp first centre at bins (3, 7)
    m = decode_marks(occ, cnt, off, gh, gw, tau=0.5, scale_xy=(1.0, 1.0))
    check(m.shape == (1, 4) and torch.allclose(m[0, :2], torch.tensor([2 * 14 + 3.5, 1 * 14 + 7.5]), atol=1e-4) and m[0, 3] == 0,
          'sharp offsets decode to the bin centre', got=m.tolist())
    cnt[6] = -0.4                                                      # P(two | occupied) = 0.40, second slot flat
    m = decode_marks(occ, cnt, off, gh, gw, tau=0.3, scale_xy=(2.0, 2.0))
    p, two = torch.sigmoid(torch.tensor(5.0)).item(), torch.sigmoid(torch.tensor(-0.4)).item()
    want = [[(28 + 3.5) / 2, (14 + 7.5) / 2, p, 0.0], [(28 + 7.0) / 2, (14 + 7.0) / 2, p * two, 1.0]]
    check(torch.allclose(m, torch.tensor(want), atol=1e-4), 'flat second slot decodes to the square centre', got=m.tolist(), want=want)
    check(decode_marks(occ, cnt, off, gh, gw, tau=0.5, scale_xy=(2.0, 2.0)).shape == (1, 4), 'second centre needs P(2) >= tau')
    check(decode_marks(occ, cnt, off, gh, gw, tau=0.9999, scale_xy=(1.0, 1.0)).shape == (0, 4), 'nothing above tau')


def test_decode_rejects_wrong_shapes():
    gh, gw = 4, 4
    try:
        decode_marks(torch.zeros(gh * gw + 1), torch.zeros(gh * gw), torch.zeros(gh * gw, C.CAP, 2, C.BINS), gh, gw, 0.5,
                     (1.0, 1.0))
        raise AssertionError('wrong occupancy shape accepted')
    except ValueError:
        pass
