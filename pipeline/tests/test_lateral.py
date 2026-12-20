import numpy as np
from scripts.regions import blur


def test_separate_coarse_exposure_from_pigment_detail():
    from scripts.lateral import relax
    y,x=np.mgrid[:88,:170]
    weight=np.exp(-((x-79)/44.)**4).astype('f')
    # A broad exposure edge across a cheek and a thin pigmentation line.
    broad=np.where(x<80,-.1,.187).astype('f')
    texture=.061*np.sin(2.62*y)
    log=np.repeat((broad+texture)[...,None],3,2).astype('f')
    low=blur(log,6.)
    out=relax(log,low,np.zeros_like(log),weight,.88,.22,1.)
    assert (out[14,96,0]-out[14,58,0])<.081
    assert np.std(out[15:66,66,0])>.038
    np.testing.assert_allclose(out[:,-1],log[:,-1],atol=.00001)


def test_conserve_forehead_mark_and_inner_lips():
    from scripts.lateral import regional
    xyz=np.array([[0,60,119],[60.,-5,78.],[2.,-31.,99.],[67.,0,-20.],
                   [-56.,5,79.],[0.,-69,91.],[11.,8.,114.]])
    w=regional(xyz,np.ones(len(xyz)))
    assert w[0]<.1 and w[1]>.9 and w[2]<.1
    assert w[3]==0 and w[4]>.69 and w[5]>.47 and w[6]>.33
    np.testing.assert_allclose(regional(xyz,np.zeros(len(xyz))),0.,atol=1e-6)


def test_oblique_region_stat_responds_to_exposure_step():
    from scripts.lateral import edge_risk
    m=np.ones((200,290),bool)
    v=np.ones((200,290,3),'f')*.17
    v[:,152:]+=.29
    a=edge_risk(v,m,1.)
    b=edge_risk(blur(v,24.),m,1.)
    assert a['p999']>2*b['p999'] and b['rms']<a['rms']


def test_diffuse_only_the_abrupt_boundary_components():
    from scripts.lateral import connect
    y,x=np.mgrid[:201,:360].astype('f')
    log=np.repeat(np.where(x<213,.182,-.058)[...,None],3,2).astype('f')
    blemish=np.exp(-(((x-148)/5.)**2+((y-112)/7.)**2))
    log-=.613*blemish[...,None]
    correction,confidence=connect(log,np.ones_like(x,'f'),1.,
                     dict(wide=74.,fine=8.,rate=.91,falloff=.164,limit=.234))
    current=log+correction
    assert current[112,148,0]-current[112,136,0]<-.48
    assert confidence[112,148]<.25
    assert np.abs(np.diff(blur(current,4.)[80,:,0])).max()<.015
    assert np.abs(current[85,10,0]-log[85,10,0])<.004
    nothing,_=connect(log,np.zeros_like(x),1.,dict(wide=74.,fine=8.,rate=.91,falloff=.164,limit=.234))
    assert not nothing.any()
