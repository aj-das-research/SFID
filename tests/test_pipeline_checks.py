"""CPU tests of the pipeline's argument and consistency checks (sfid/pipeline.py), with stand-ins for the grounder and
the heads (no model is loaded). New tests of the release."""
import copy
from types import SimpleNamespace

import pytest

from sfid import config as K
from sfid import pipeline as PL


def stub_grounder():
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=1, padding_side='right',
                          convert_tokens_to_ids=lambda t: {'<img>': 5, '</img>': 6}[t])
    proc = SimpleNamespace(image_processor=SimpleNamespace(in_token_limit=25600), image_start_token='<img>',
                           image_end_token='</img>')
    model = SimpleNamespace(image_token_index=7, token_ids={'default_mask_token_id': 9})
    return SimpleNamespace(model=model, processor=proc, tokenizer=tok, device='cpu', dtype=None)


def stub_heads(max_marks=288, tau_choices=(0.05, 0.075, 0.1, 0.15, 0.2), layers=(9, 18, 27, 36)):
    meta = {'address_head': {'layers': list(layers)},
            'verifier': {'max_marks': max_marks, 'tau_choices': list(tau_choices)}}
    return SimpleNamespace(address_head=None, verifier=None, refiner=None, vocabulary={}, meta=meta, folder='-')


def test_construction_and_its_checks():
    cfg = K.load_config()
    g = stub_grounder()
    m = PL.SFID(g, stub_heads(), cfg)
    assert m.box_chunk == 256 and m.max_marks == 288 and m.platt == (0.6672063933952228, -4.2669647006782645)
    assert g.processor.image_processor.in_token_limit == 6000 and g.tokenizer.padding_side == 'left'
    with pytest.raises(ValueError, match='caps drafts'):
        PL.SFID(stub_grounder(), stub_heads(max_marks=300), cfg)
    with pytest.raises(ValueError, match="training range"):
        PL.SFID(stub_grounder(), stub_heads(tau_choices=(0.12, 0.2)), cfg)
    with pytest.raises(ValueError, match='trained on layers'):
        PL.SFID(stub_grounder(), stub_heads(layers=(9, 18)), cfg)
    bad = copy.deepcopy(cfg)
    bad['first_pass']['layers'] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="pass 1"):
        PL.SFID(stub_grounder(), stub_heads(), bad)


def test_category_specs():
    assert PL.category_specs(['ship']) == [dict(canonical='ship', prompt='ship')]
    spec = dict(canonical='storagetank', prompt='storage tank', lae_name='storagetank')
    assert PL.category_specs([spec]) == [spec]
    with pytest.raises(ValueError, match='repeat'):
        PL.category_specs(['ship', 'ship'])
    with pytest.raises(ValueError, match='at least one'):
        PL.category_specs([])
    with pytest.raises(TypeError):
        PL.category_specs([dict(name='ship')])


def test_detect_argument_checks():
    from PIL import Image
    m = PL.SFID(stub_grounder(), stub_heads(), K.load_config())
    with pytest.raises(ValueError, match='refine=False'):
        m.detect(Image.new('RGB', (8, 8)), ['ship'], protocol='annotated')
    with pytest.raises(ValueError, match='RGB'):
        m.detect(Image.new('L', (8, 8)), ['ship'], protocol='annotated', dataset='DIOR')
    with pytest.raises(ValueError, match='unknown protocol'):
        m.detect(Image.new('RGB', (8, 8)), ['ship'], protocol='paper', dataset='DIOR')
