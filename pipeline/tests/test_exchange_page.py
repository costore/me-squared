"""One local file with relative links, JSON isolation and auditable camera labels."""
import json
from pathlib import Path
import pytest
from scripts import exchange_page as p


def test_local_template_privacy_and_relative_links(tmp_path):
    page=tmp_path/'reports'/'x'
    document=tmp_path/'outputs'/'角色 01.blend'
    assert p.link(document,page).startswith('../../outputs/%')
    assert ' ' not in p.link(document,page) and '角色' not in p.link(document,page)
    text='</script><script>alert("not markup")</script>'
    payload=p.embed(dict(note=text))
    assert '<script>' not in payload and json.loads(payload)['note']==text
    html=p.render(dict(note=text))
    assert html.count(payload)==1 and '%%' not in html
    assert 'connect-src' in html and 'http://' not in html and 'https://' not in html
    assert 'type="range"' in html


def test_regional_panel_uses_differences_from_native():
    samples={'regions':{'hair':dict(mae=.1,bias_rgb=[.2,.3,.1],delta_e=4.2,expected_detail=.023,imported_detail=.035)}}
    out=p.metrics(samples)
    assert len(out)==1 and out[0]['name']=='头发'
    assert out[0]['error']==pytest.approx(25.5)
    assert out[0]['difference']==pytest.approx(51.)
    assert out[0]['detail']==pytest.approx(.035/.023)
