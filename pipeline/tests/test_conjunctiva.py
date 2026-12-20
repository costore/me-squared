import numpy as np


def test_vessels_are_resolved_on_the_sclera_only_and_reproducible():
    from scripts.conjunctiva import atlas
    color,capillary=atlas(582,512,.34,.58)
    assert np.allclose(color,atlas(582,512,.34,.58)[0])
    assert color.min()>.005 and color.max()<.88
    y,x=np.mgrid[-1:1:512j,-1:1:512j]
    assert np.count_nonzero(capillary[np.hypot(x,y)<=.34])==0
    valid=(np.hypot(x,y)>.42)&(np.hypot(x,y)<.85)&(abs(y)<.21)
    assert .002<np.mean(capillary[valid]>.16)<.26
    assert (color[valid,0]-color[valid,2]).mean()>.02
    assert np.std(color[valid,1])>.016


def test_iris_chroma_keeps_the_measured_asymmetry_and_reduces_the_cast():
    from scripts.conjunctiva import pigment
    a=np.array([1.11,.94,.81])
    b=np.array([1.21,1.15,.63])
    x=pigment(a,.58)
    y=pigment(b,.58)
    assert (x>0.).all() and (y>0.).all()
    assert 1.0<y[1]/y[2]<b[1]/b[2]
    assert np.linalg.norm(y-x)>.025
