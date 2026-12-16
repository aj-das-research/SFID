"""CPU tests of the NVIDIA-file fetcher's checks (sfid/nvidia_files.py); no network. New tests of the release."""
import pytest

from sfid import nvidia_files as N


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv('SFID_CACHE', str(tmp_path / 'cache'))
    return N.cache_dir()


def test_pins():
    assert N.REVISION == '783f656d127ee498137b5ff52603ce36c292d317'
    assert N.url('other_metric.py') == ('https://raw.githubusercontent.com/NVlabs/Eagle/783f656d127ee498137b5ff52603ce36c292d317/'
                                        'Embodied/evaluation/metrics/other_metric.py')
    assert N.FILES['inference_grounding_ddp.py'][1] == '0a08b029a2633b6293eb0428a806c08041a352e497a917fea84d32d6472c40ac'
    assert N.FILES['other_metric.py'][1] == '86999ceb31eafd64da5111c0545bee66a2fe9bca2eb2ca68d993d043d1858a36'


def test_tampered_cache_raises(cache):
    cache.mkdir(parents=True)
    (cache / 'other_metric.py').write_text('def calculate_iou(a, b): return 1.0\n')
    with pytest.raises(ValueError, match='expected'):
        N.ensure('other_metric.py')


def test_missing_without_download_raises(cache):
    with pytest.raises(FileNotFoundError, match='fetch_nvidia_files'):
        N.ensure('inference_grounding_ddp.py', download=False)
    with pytest.raises(KeyError):
        N.ensure('unknown.py')


def test_local_copy_is_hash_checked(cache, tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    for name in N.FILES:
        (src / name).write_text('# not the pinned file\n')
    with pytest.raises(ValueError, match='not the one SFID was evaluated with'):
        N.copy_from(src)
    assert not (cache / 'inference_grounding_ddp.py').exists(), 'nothing is cached after a failed check'
