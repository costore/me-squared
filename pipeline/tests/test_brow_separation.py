import numpy as np
import pytest
from scripts import brow_separation as s


def patches():
    y,x=np.mgrid[:156,:256]
    base=np.stack([.59+.00005*y,.47+.00005*y,.37+.00005*y],axis=2)
    p=np.sin(x*.33)*np.sin(y*.45)*.0055
    ink=np.exp(-((x-.4*y-98.)/1.44)**2)*.094
    knot=np.exp(-((x-62.)**2+(y-105.)**2)/(1.16**2))*.077
    area=np.exp(-.5*((x-128.)/88.)**4)*np.exp(-.5*((y-79.)/53.)**4)
    area[:10]=area[-10:]=area[:,:10]=area[:,-10:]=0.
    return (base+(p-ink-knot)[:,:,None]).astype('f'),area.astype('f'),ink,knot


def test_ridge_reduction_locality_isotropic_mole_and_chroma():
    rgb,mask,line,mole=patches()
    proposal=s.ridges(rgb,mask,1.)
    out=s.apply(rgb,proposal,1.)
    np.testing.assert_array_equal(out[mask==0],rgb[mask==0])
    hit=(line>.074)&(mask>.9)
    assert (out-rgb)[hit].mean()>.032
    assert np.max(abs(out-rgb)[mole>.05])<.013
    np.testing.assert_allclose(out[:,:,0]-out[:,:,1],rgb[:,:,0]-rgb[:,:,1],atol=3.e-6)
    assert np.mean(abs(out-rgb)[(line<.0004)&(mole<.0004)])<.0004
    np.testing.assert_array_equal(s.apply(rgb,proposal,0.),rgb)
    with pytest.raises(ValueError):
        s.apply(rgb,proposal,-.05)


def test_disallow_broad_colour_change_and_retain_flat_regions():
    a,w,_,_=patches()
    x=np.arange(a.shape[1])[None,:,None]
    smooth=np.full_like(a,.53)-.103*np.exp(-.5*((x-127.)/39.)**2)
    assert np.max(abs(s.ridges(smooth.astype('f'),w,1.)))<1.e-6
    with pytest.raises(ValueError):
        s.ridges(a,np.zeros_like(w)-.01,1.)


def test_stroke_region_requires_both_geometry_and_the_anatomical_prior():
    ridge=np.ones((48,48),'f')
    hairs=ridge.copy()
    hairs[:,22:]=0.
    label=ridge.copy()
    label[16:]=0.
    support=s.intersection(label,hairs,ridge)
    assert support[2,3]>.8
    assert not np.any(support[16:])
    assert not np.any(support[:,22:])


def test_variant_masks_preserve_border_and_give_ordered_dark_tone(tmp_path,monkeypatch):
    import cv2 as cv
    from scripts.common import write,digest
    from scripts.pigment_delta import adopt
    from scripts.palpebral import map_data
    monkeypatch.setattr(s,'CP',tmp_path)
    parent=tmp_path/'s1'
    parent.mkdir()
    lab=tmp_path/'diag'
    lab.mkdir()
    rgb,mask,line,mole=patches()
    cv.imwrite(str(parent/'albedo.png'),(rgb[:,:,::-1]*65535).astype('u2'))
    m=map_data(parent/'albedo.png')
    delta=s.ridges(m,mask,1.)[4:-4,8:-8]
    file=lab/'footprint.npz'
    np.savez(file,box=[8,4,248,152],delta=delta)
    write(lab/'footprint.json',dict(base=digest(parent/'albedo.png'),source=parent.name,
              settings=s.OPT,data=digest(file)))
    rows=s.variants(parent,lab,{})
    out=[map_data(tmp_path/t['folder']/'albedo.png') for t in rows]
    assert rows[0]['channels']=={} and len(rows)==len(s.OPT['rows'])
    for i,a in enumerate(out):
        np.testing.assert_array_equal(a[:4],m[:4])
        if i:
            assert np.mean((a-out[i-1])[line>.07])>0.
            assert rows[i]['channels']['albedo']['sha']==digest(tmp_path/rows[i]['folder']/'albedo.png')


def test_paired_residual_spots_a_ghost_line_without_benefit_from_smoothing():
    base,mask,line,mole=patches()
    fixed=s.apply(base,line.astype('f'),.72)
    a=s.measure(base,base,base,line,mask,1.)
    b=s.measure(base,base,fixed,line,mask,1.)
    c=s.measure(base,base,np.full_like(fixed,.55),line,mask,1.)
    assert np.all(np.array(b['ghost'])<np.array(a['ghost'])*.72)
    assert s.passes(a,b)
    assert not s.passes(a,c)
    with pytest.raises(s.Absent):
        s.measure(base,base,fixed,line,mask*0.,1.)
