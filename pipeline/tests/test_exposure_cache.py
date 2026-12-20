import pytest
from scripts.common import write,read,digest
from scripts import exposure_cache as cache


def fixture(path,backends=('GPU','CPU','CPU')):
    doc=path/'plan.json'
    write(doc,dict(trials=[1,2,3]))
    for i,device in enumerate(backends):
        png=path/f'{i:03d}.png'
        png.write_bytes(b'cache fixture '+bytes([i]))
        write(png.with_suffix('.json'),dict(plan=digest(doc),number=i,sha=digest(png),
             lens=35.,position=[0.,.1,.3],device=device))


def test_only_same_device_same_plan_is_preserved(tmp_path):
    fixture(tmp_path)
    assert cache.retain_cpu(tmp_path)==[1,2]
    d=tmp_path/'cpu'
    assert not (d/'000.png').exists()
    assert digest(d/'plan.json')==digest(tmp_path/'plan.json')
    assert digest(d/'001.png')==digest(tmp_path/'001.png')
    assert not (d/'series.json').exists()
    assert cache.retain_cpu(tmp_path)==[]
    assert read(d/'001.json')['device']=='CPU'
    write(d/'plan.json',dict(trials=[4,5,6]))
    with pytest.raises(ValueError):
        cache.retain_cpu(tmp_path)


def test_partial_image_is_ignored_and_tampering_is_fatal(tmp_path):
    fixture(tmp_path,('GPU','CPU'))
    path=tmp_path/'002.partial.png'
    path.write_bytes(b'partial')
    assert cache.retain_cpu(tmp_path)==[1]
    assert not (tmp_path/'cpu/002.png').exists()
    (tmp_path/'001.png').write_bytes(b'broken')
    with pytest.raises(ValueError):
        cache.retain_cpu(tmp_path)
