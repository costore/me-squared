import numpy as np
import pytest
from scripts import bristles as b


def test_oblique_stubble_outside_the_silhouette_is_distinct_from_an_edge():
    t,d=np.mgrid[:130,-20:23]
    base=np.where(d<=0,.72,.53)
    obs=base-.24*np.exp(-((t-35.-d*.73)/.87)**2)*((d>0)&(d<10))
    keep=np.ones(len(t),bool)
    keep[85:96]=False
    power,angle,extent=b.peaks(obs,d[0],keep,1.)
    i=power.argmax()
    assert abs(i-35.)<1.5 and .46<angle[i]<1.03 and 6.1<extent[i]<11.7
    assert power[i]>.064 and b.peaks(base,d[0],keep,1.)[0].max()<1e-6
    obs[~keep]=.061
    np.testing.assert_allclose(b.peaks(obs,d[0],keep,1.),(power,angle,extent))


def test_new_guides_start_inside_the_surface_and_point_only_outward():
    from scripts.camera import Camera
    cam=Camera(720,940,[.0,.0,.0,.0,.0,500.,1714])
    roots=np.array([[-70.,2.,35.],[70.,4.,33.]])
    normal=np.array([[-1.,0.,.15],[1.,0.,.15]])
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    directions=np.array([[-1.,.84],[1.,.48]])
    z=b.stems(cam,roots,normal,directions,np.array([6.2,7.3]),np.array([.2,-.2]),11)
    assert z.shape==(2,11,3)
    assert ((z[:,0]-roots)*normal).sum(1).max()<-.016
    assert ((z[:,-1]-roots)*normal).sum(1).min()>1.
    projected=cam.project(z)
    assert projected[0,-1,0]<projected[0,0,0]-4.8 and projected[1,-1,1]>projected[1,0,1]+2.
    with pytest.raises(ValueError):
        b.stems(cam,roots,normal,directions,np.array([6.2,-.3]),np.array([.2,-.2]),11)


def test_bristle_score_ignores_background_cast_but_detects_missing_tips():
    t,d=np.mgrid[:119,-20:23]
    x=np.where(d>=0,.45,.66)
    y=x*(1.-.48*(((t-2*d)%12==0)&(d>1)&(d<11)))
    w=np.ones(len(d),bool)
    w[25:55]=False
    m=b.score(y,x,d[0],w)
    assert m['loss']>.016 and m['mass']>.008 and m['texture']>.014
    assert b.score(y,y,d[0],w)['loss']<1e-6
    assert b.score(y,y*1.047,d[0],w)['loss']<1e-5
    x[~w]=.77
    assert m==b.score(y,x,d[0],w)


def test_density_variation_preserves_old_roots_and_cannot_create_collisions():
    root=np.array([[.00,.04,.05],[.01,.05,.06],[.28,.07,.09],[.74,.1,.21]])
    prior=np.array([[.7,.04,.15]])
    selected=b.separate(root,prior,.156)
    assert selected.tolist()==[0,2]
    nearest=b.separate(root,prior,.096)
    assert 1 not in nearest and 0 in nearest


def test_unresolved_hairs_do_not_change_central_whiskers():
    p=np.zeros((2,11,3))
    r=np.ones(p.shape[:2])*.018
    c=np.ones(2)*.24
    extra=np.stack([p[0]+1,p[1]+2])
    data=dict(positions=extra,radii=np.full_like(r,.045),strength=np.array([.7,.4]),
               side=np.array([-1,1]),pigment=np.array([.015,.04]),blend=np.array([1.,0.]),rank=np.array([.32,.52]))
    q,g,h,n=b.blend(p,r,c,data,[.57,.41,1.,1.8,.73])
    assert q.shape==(3,11,3) and np.array_equal(q[:2],p)
    assert np.array_equal(g[1],r[1]) and np.array_equal(h[1:],np.array([.24,.015]))
    assert g[0,0]>.024 and n['added']==1


def test_contour_groom_needs_improvement_on_both_cheeks_and_preserves_skin_signal():
    a=dict(loss=.116,face=.023,mass=.026,texture=.046,patch=.034,shadow=.008)
    b0=dict(a,loss=.076,mass=.013,texture=.029,patch=.037)
    c=dict(b0,loss=.053,face=.037)
    baseline=[a,a]
    assert b.pass_level(baseline,[b0,b0])
    assert not b.pass_level(baseline,[c,b0])
    assert not b.pass_level(baseline,[b0,a])
    assert b.pick([dict(fit=q) for q in [baseline,[c,b0],[b0,b0]]])==2


def test_full_frame_gate_needs_both_sides_a_stable_face_and_provenance():
    from scripts.revision import edits
    a=dict(loss=.116,face=.023,mass=.026,texture=.046,patch=.034)
    item=dict(a,loss=.076,mass=.013,texture=.029,patch=.037)
    blank=dict(fit=[a,a],held=[a,a])
    good=dict(fit=[item,item],held=[item,item])
    qc=dict(aligned=np.array([.89,.889]),dino=np.array([.052,.0524]),
            regional=np.full((2,4),.03))
    meta=dict(added=32,total=160,primary=12,nearby=20,peak_mm=.061,sides=[22,10])
    assert b.verified(blank,good,meta,qc)
    prior=dict(meta,peak_mm=.072,added_max_mm=.054,increased_max_mm=.065)
    assert b.verified(blank,good,prior,qc)
    assert not b.verified(blank,good,dict(prior,added_max_mm=.071),qc)
    assert not b.verified(blank,good,dict(prior,increased_max_mm=.07),qc)
    assert not b.verified(blank,dict(good,held=[a,item]),meta,qc)
    assert not b.verified(blank,good,dict(meta,nearby=13),qc)
    assert not b.verified(blank,good,meta,dict(qc,aligned=[.89,.865]))
    assert edits(dict(native={'bristles':{}}))==['bristles']
