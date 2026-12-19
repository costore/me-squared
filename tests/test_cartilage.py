import numpy as np


def test_scan_recovery_uses_integrity_pin_and_license(tmp_path):
    import hashlib,zipfile,pytest
    from scripts.cartilage import unpack
    path=tmp_path/'a.zip'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('Ear_obj.obj','v 0 0 0\nv 1 0 0\nv 0 1 0\nf 3 1 2\n')
        z.writestr('license.txt','Example')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='checksum'):
        unpack(path,sha[1:])
    (v,f)=unpack(path,sha)
    assert v.shape==(3,3) and f.tolist()==[[2,0,1]]


def test_masked_gradient_matching_rejects_shadow_gaps_and_low_order_tilt():
    from scripts.cartilage import detail
    y,x=np.mgrid[-50:51,-50:51].astype('f')
    valid=(abs(x)<35)&(abs(y)<35)
    base=3+x*.045+y*.104
    relative=.4+base+x*.051-y*.038
    relative[~valid]=500
    d=detail(base,relative,valid,12)
    assert abs(d).max()<1e-4
    relative[48:54,48:54]+=.88
    d=detail(base,relative,valid,12)
    assert d[50,50]>.69 and np.max(abs(d[~valid]))<.001


def test_transfer_is_a_local_deformation_without_a_mesh_seam():
    from scripts.cartilage import integrate
    x,y=np.mgrid[-10:11,-10:11].astype(float)
    i=np.arange(x.size).reshape(x.shape)
    v=np.c_[x.ravel(),y.ravel(),x.ravel()*0.]
    q=np.array([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]]).reshape(4,-1).T
    outside=(np.hypot(x,y)>=6).ravel()
    weight=np.where(outside,0.,1.)
    amount=np.exp(-.5*(x*x+y*y)/3).ravel()
    h=integrate(v,q,amount,weight,.3,1.)
    assert h.max()>.56 and np.min(h)>=-.08 and np.all(h[outside]==0.)
