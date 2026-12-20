import numpy as np
import pytest
from scripts import skin_isolation as study


def test_probe_distinguishes_fixed_tint_from_displacement_and_positive_hair_extinction():
    w=np.ones((90,120),'f')
    y,x=np.indices(w.shape)
    a=.57+.024*np.sin(.64*x)
    b=a+.035*np.sin(1.44*y)
    darker=a-.11*np.exp(-.025*(y-42)**2)
    score=study.relation(a,b,w,1.)
    assert score['residual']>.006
    assert abs(score['correlation'])<.1
    assert study.relation(a,a,w,1.)['residual']==0.
    assert study.relation(a,2.*a,w,1.)['correlation']>.999
    assert study.relation(a,darker,w,1.)['drop']>.01
    with pytest.raises(ValueError):
        study.relation(a,darker,np.zeros_like(a),1.)


def test_interaction_of_glasses_and_hair_is_not_counted_twice():
    y,x=np.indices((68,94))
    base=.4+x*.0006
    glasses=.05*(x>35)
    hair=.21*(y>23)
    both=base-glasses-hair+glasses*hair
    split=study.separate(both,base-hair,base-glasses,base)
    np.testing.assert_allclose(split['interaction'],glasses*hair,atol=1.e-12)
    np.testing.assert_allclose(split['glasses']+split['brows'],base-both,atol=1.e-12)
    with pytest.raises(ValueError):
        study.separate(both,base[1:],base-glasses,base)


def test_readable_native_plate_needs_declared_pixels(tmp_path):
    from PIL import Image
    from scripts.common import write,digest
    source=tmp_path/'diag'
    output=tmp_path/'report'/'skin.png'
    source.mkdir()
    a=np.zeros((1256,1160,3),'u1')
    a[:314,:580,:]=[70,92,45]
    Image.fromarray(a).save(source/'evidence.png')
    with pytest.raises(FileNotFoundError):
        study.plate(source,output)
    write(source/'analysis.json',dict(version='trial',backend='CPU',series='a'*64))
    proof=study.plate(source,output)
    t=np.asarray(Image.open(output))
    assert t.shape[1]>1160 and t.shape[0]>1256
    assert int(np.all(t==[70,92,45],axis=2).sum())==314*580
    assert proof['sha']==digest(output)
