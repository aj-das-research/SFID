"""CPU tests of the released-weights format (sfid/weights.py): round trip and every refusal. New tests of the release."""
import json

import pytest
import torch

from sfid import weights as Wt

SMALL = {'address_head': dict(vit_dim=12, llm_dim=16, n_layers=4, d=32, depth=2, heads=4, mlp=64),
         'verifier': dict(vit_dim=16, llm_dim=32, d=32, bin_dim=8, hidden=32, ff=32, heads=4),
         'refiner': dict(depth=18)}
VOCAB = [['DIOR', 'airplane'], ['DIOR', 'ship'], ['DOTAv2', 'ship']]


def write_folder(folder):
    torch.manual_seed(0)
    meta = {'format': Wt.FORMAT}
    shas, mods = {}, {}
    for part, name in Wt.FILES.items():
        m = dict(file=name, kwargs=SMALL[part])
        if part == 'refiner':
            m.update(vocabulary=VOCAB, constants=dict(CTX=2.0, S_MIN=32.0, R=128, BINS=16))
        module = Wt.build(part, m)
        Wt.save_state_dict(module, folder / name)
        m.update(sha256=Wt.sha256_file(folder / name), parameters=sum(p.numel() for p in module.parameters()))
        meta[part] = m
        mods[part] = module
    meta['address_head']['layers'] = [9, 18, 27, 36]
    meta['verifier'].update(drafter_sha256=meta['address_head']['sha256'], tau_choices=[0.05, 0.075, 0.1, 0.15, 0.2],
                            max_marks=288)
    (folder / Wt.META).write_text(json.dumps(meta))
    return meta, mods


def test_round_trip(tmp_path):
    meta, mods = write_folder(tmp_path)
    heads = Wt.load_heads(tmp_path, 'cpu')
    for part in Wt.FILES:
        a, b = getattr(heads, part).state_dict(), mods[part].state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), part
        assert not getattr(heads, part).training, 'loaded in evaluation mode'
    assert heads.vocabulary == {('DIOR', 'airplane'): 0, ('DIOR', 'ship'): 1, ('DOTAv2', 'ship'): 2}


def rewrite(folder, change):
    meta = json.loads((folder / Wt.META).read_text())
    change(meta)
    (folder / Wt.META).write_text(json.dumps(meta))


def test_refusals(tmp_path):
    write_folder(tmp_path)
    rewrite(tmp_path, lambda m: m['verifier'].update(drafter_sha256='0' * 64))
    with pytest.raises(ValueError, match='trained on drafts'):
        Wt.load_heads(tmp_path, 'cpu')
    write_folder(tmp_path)
    rewrite(tmp_path, lambda m: m['refiner'].update(parameters=1))
    with pytest.raises(ValueError, match='parameters'):
        Wt.load_heads(tmp_path, 'cpu')
    write_folder(tmp_path)
    rewrite(tmp_path, lambda m: m['refiner'].update(constants=dict(CTX=3.0, S_MIN=32.0, R=128, BINS=16)))
    with pytest.raises(ValueError, match='constants'):
        Wt.load_heads(tmp_path, 'cpu')
    write_folder(tmp_path)
    blob = bytearray((tmp_path / 'verifier.safetensors').read_bytes())
    blob[-1] ^= 1
    (tmp_path / 'verifier.safetensors').write_bytes(bytes(blob))
    with pytest.raises(ValueError, match='sha256'):
        Wt.load_heads(tmp_path, 'cpu')
    write_folder(tmp_path)
    rewrite(tmp_path, lambda m: m.update(format='other'))
    with pytest.raises(ValueError, match='format'):
        Wt.load_heads(tmp_path, 'cpu')
    with pytest.raises(FileNotFoundError):
        Wt.load_heads(tmp_path / 'nowhere', 'cpu')


def test_state_with_extra_keys_is_refused(tmp_path):
    """A research state (or any state) with keys the module lacks does not load: load_state_dict is strict."""
    meta, mods = write_folder(tmp_path)
    from safetensors.torch import save_file
    state = {k: v.contiguous() for k, v in mods['address_head'].state_dict().items()}
    state['exp_avg.vit_proj.weight'] = torch.zeros(1)
    save_file(state, str(tmp_path / 'address_head.safetensors'))
    rewrite(tmp_path, lambda m: (m['address_head'].update(sha256=Wt.sha256_file(tmp_path / 'address_head.safetensors')),
                                 m['verifier'].update(drafter_sha256=Wt.sha256_file(tmp_path / 'address_head.safetensors'))))
    with pytest.raises(RuntimeError, match='Unexpected key'):
        Wt.load_heads(tmp_path, 'cpu')
