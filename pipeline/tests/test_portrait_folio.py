import pytest
from scripts import portrait_folio as p


def test_named_camera_and_head_inventory_consistent():
    groups=['01 • Face','02 • Eyes','03 • Mouth','04 • Groom','05 • Spectacles']
    rows=dict(feature=dict(groups=groups,lights=['L','Key'],camera='cam',glasses=True,
                           body='p',textures=17,subject=49,visible=49,frame=[3277,4096]),
              macro=dict(groups=groups,lights=['M'],camera='lens',glasses=False,
                           body='p',textures=17,subject=49,visible=26,frame=[4096,2662]))
    rules=dict(feature=dict(glasses=True,frame=[3277,4096]),macro=dict(glasses=False,frame=[4096,2662]))
    assert p.matches(rows,rules,17)
    for k,v in [('body','q'),('camera','cam'),('glasses',True),('frame',[0,0]),('visible',49),
              ('textures',16),('subject',117),('groups',groups[:-1])]:
        assert not p.matches(dict(rows,macro=dict(rows['macro'],**{k:v})),rules,17)
    with pytest.raises(ValueError):
        p.matches({},rules,17)


def test_registered_model_and_reference_plate(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    a,b=(tmp_path/n for n in ('portrait.blend','face.png'))
    a.write_bytes(b'linear')
    b.write_bytes(b'colour')
    q=p.verify(a,p.digest(a),b,p.digest(b))
    assert str(q['source'])=='portrait.blend'
    with pytest.raises(ValueError):
        p.verify(a,p.digest(b),b,p.digest(a))
