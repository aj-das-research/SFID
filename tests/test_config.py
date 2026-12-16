"""CPU tests of the configuration (configs/sfid.json, sfid/config.py): the paper's settings and the validation.
New tests of the release."""
import copy
import json

import pytest

from sfid import config as K


def test_paper_settings():
    cfg = K.load_config()
    a, b = cfg['protocols']['annotated'], cfg['protocols']['all']
    assert (a['tau_draft'], a['presence_weighting'], a['theta'], a['kappa'], a['tau_final']) == (0.15, False, None, 0.6, 0.4)
    assert (b['tau_draft'], b['presence_weighting'], b['theta'], b['kappa'], b['tau_final']) == (0.1, True, None, 0.6, 0.45)
    assert cfg['drafts']['platt'] == {'a': 0.6672063933952228, 'b': -4.2669647006782645}
    assert cfg['drafts']['max_drafts'] == 288 and cfg['box_step']['max_drafts_per_call'] == 256
    assert cfg['refiner'] == {'gate_px': 128, 'weight': 0.5}
    assert cfg['without_refiner'] == {'annotated': {'theta': None, 'kappa': 0.6, 'tau_final': 0.25},
                                      'all': {'theta': None, 'kappa': 0.6, 'tau_final': 0.35}}
    assert cfg['first_pass']['layers'] == [9, 18, 27, 36]
    g = cfg['grounder']
    assert g['repo_id'] == 'shubhampatle/ParallelInstanceDecoding-LocateAnything-3B'
    assert g['revision'] == 'a9af5d4e08cf027ec60dc22ea676e578f0642418'
    assert g['export_identity'] == {'checkpoint_sha256': 'a1f8da46db0b3447b59900a848b035a11aeefa5b465f7a5faf6e2e64f52aedf3',
                                    'method': 'refwave', 'step': 2400}
    assert (g['dtype'], g['vision_attention'], g['image_token_limit'], g['fp32_rope_cache']) == ('bfloat16', 'sdpa', 6000, True)


def test_protocol_settings():
    cfg = K.load_config()
    assert K.protocol_settings(cfg, 'annotated', True)['tau_final'] == 0.4
    s = K.protocol_settings(cfg, 'annotated', False)
    assert s['tau_final'] == 0.25 and s['tau_draft'] == 0.15, 'without the refiner: its own cell, the same drafts'
    s = K.protocol_settings(cfg, 'all', False)
    assert s['tau_final'] == 0.35 and s['tau_draft'] == 0.1 and s['presence_weighting'] is True
    with pytest.raises(ValueError, match='unknown protocol'):
        K.protocol_settings(cfg, 'paper', True)


def write(tmp_path, cfg):
    p = tmp_path / 'sfid.json'
    p.write_text(json.dumps(cfg))
    return p


def test_validation_rejects_malformed_configs(tmp_path):
    base = json.loads(K.DEFAULT_CONFIG.read_text())
    bad = copy.deepcopy(base); del bad['protocols']['all']['kappa']
    with pytest.raises(KeyError, match='missing keys'):
        K.load_config(write(tmp_path, bad))
    bad = copy.deepcopy(base); bad['refiner']['extra'] = 1
    with pytest.raises(KeyError, match='unknown keys'):
        K.load_config(write(tmp_path, bad))
    bad = copy.deepcopy(base); bad['protocols']['annotated']['tau_final'] = '0.4'
    with pytest.raises(TypeError):
        K.load_config(write(tmp_path, bad))
    bad = copy.deepcopy(base); bad['drafts']['max_drafts'] = True
    with pytest.raises(TypeError):
        K.load_config(write(tmp_path, bad))
    bad = copy.deepcopy(base); bad['protocols']['all']['tau_draft'] = 1.5
    with pytest.raises(ValueError):
        K.load_config(write(tmp_path, bad))
    bad = copy.deepcopy(base); bad['format'] = 'sfid-config/0'
    with pytest.raises(ValueError, match='format'):
        K.load_config(write(tmp_path, bad))
    with pytest.raises(FileNotFoundError):
        K.load_config(tmp_path / 'missing.json')
