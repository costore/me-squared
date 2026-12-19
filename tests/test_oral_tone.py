import numpy as np


def data():
    y,x=np.indices((130,212),dtype='f')
    seam=66.+3*np.sin(np.arange(x.shape[1],dtype='f')/21.)
    d=y-seam[None,:]
    m=((abs(x-107.)<102.)&(abs(d)<43)).astype('f')
    a=np.empty(x.shape+(3,),'f')
    a[:]=np.array([.448,.21,.171])
    held=((x//9+y//7)%7==3)
    return a,m,seam,d,held


def test_per_lip_colour_can_change_without_baking_the_contact_shadow():
    from scripts.oral_tone import changes
    target,m,edge,d,held=data()
    current=target.copy()
    current[d>2.]*=np.array([.84,1.07,1.14])
    current[d<-2.]*=np.array([1.19,1.04,1.04])
    r=changes(target,current,m,edge,held,1.,.69)
    assert np.max(abs(r[abs(d)<2.]))==0.
    assert np.max(abs(r[m==0.]))==0.
    upper=(m>.9)&(d<-9)&(d>-26)
    lower=(m>.9)&(d>9)&(d<26)
    assert np.mean(r[upper][:,0])<-.126
    assert np.mean(r[lower][:,0])>.135 and np.mean(r[lower][:,2])<-.071


def test_fit_is_independent_of_held_colour_and_extreme_overexposures():
    from scripts.oral_tone import changes
    a,m,edge,d,held=data()
    b=a*.7
    ref=changes(a,b,m,edge,held,1.,.71)
    a[held]=.933
    b[held]=.314
    tmp=changes(a,b,m,edge,held,1.,.71)
    assert np.allclose(ref,tmp,atol=2e-6)
    a[~held]=1.
    b[~held]=0.
    limited=changes(a,b,m,edge,held,1.,.71)
    assert np.max(abs(limited))<.454


def test_forbidden_contact_line_does_not_lift_the_rendered_gap():
    from scripts.oral_tone import changes
    a,m,edge,d,held=data()
    b=a.copy()
    b[abs(d)<2.3]=.002
    result=changes(a,b,m,edge,held,1.,.69)
    assert np.max(abs(result))<.0001
