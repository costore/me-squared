"""The accessory must have exactly the same world surfaces as the measured parts."""
import pytest
import numpy as np
from scripts import accessory as ac


def sample():
    mesh=np.array([[0.,1.,2.],[1.,0.,.4],[2.,2.,0.]])
    tri=np.arange(3).reshape(1,3)
    return {name:(mesh.copy(),tri.copy()) for name in ac.NAMES}


def test_surface_matching_checks_geometry_winding_names_and_index_count():
    a,b=sample(),sample()
    assert len(a)==23 and ac.delta(a,b)==[]
    out=ac.match(a,b)
    assert out['max_error_mm']==0. and out['triangles']==len(a)
    for typ in ('moved','reversed','gap','nan','removed'):
        b=sample()
        mesh,tri=b['Lens.L']
        if typ=='moved':
            mesh[0,0]+=.0005
        if typ=='reversed':
            tri[0]=[1,0,2]
        if typ=='gap':
            b['Lens.L']=mesh,tri[:0]
        if typ=='nan':
            mesh[2,1]=np.nan
        if typ=='removed':
            del b['Lens.L']
        with pytest.raises(ValueError):
            ac.match(a,b)


def test_swap_whitelist_includes_both_sides_and_preserves_arms():
    old,new=sample(),sample()
    for k in ac.CHANGED:
        new[k][0][0,0]+=1
    assert len(ac.CHANGED)==5 and ac.approved(old,new)==sorted(ac.CHANGED)
    new['Temple.R'][0][0,1]+=.003
    with pytest.raises(ValueError):
        ac.approved(old,new)


def test_proof_rejects_a_deceptive_render(tmp_path):
    import cv2 as cv
    dest=tmp_path/'image.png'
    for v in [np.zeros((32,48,3),'uint16'),np.full((32,48,3),22222,'uint16'),
              np.arange(32*48*3,dtype='uint8').reshape(32,48,3)]:
        cv.imwrite(str(dest),v)
        with pytest.raises(ValueError):
            ac.frame(dest,48,32)
    v=np.arange(32*48*3,dtype='uint16').reshape(32,48,3)*11
    cv.imwrite(str(dest),v)
    assert ac.frame(dest,48,32)['width']==48
    with pytest.raises(ValueError):
        ac.frame(dest,32,48)

def test_table_contacts_are_computed_without_transforming_the_actual_frame():
    # A triangular support with one shorter leg that must remain above the table.
    p=np.array([[-1.,0.,0.],[1.,0.,.04],[0.,1.,.02],[0.,0.,1.]])
    t=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    parts={k:(p[[i,(i+1)%3,(i+2)%3,3]],t) for i,k in enumerate('abc')}
    parts['d']=(p+np.array([0.,0.,.08]),t)
    backup=parts['a'][0].copy()
    proof=ac.support(parts)
    assert np.allclose(proof['plane_mm'],[.02,.0,.02],atol=1e-7)
    assert proof['clearance_mm']['d']==pytest.approx(.08)
    assert proof['max_crossing_mm']<1e-7
    assert np.array_equal(backup,parts['a'][0])
    with pytest.raises(ValueError):
        ac.support({'p':(p,t[:,::-1])})

def test_swap_excludes_head_and_hair_and_records_same_camera():
    import copy
    fixed=dict(snapshot='original',protected=90,packed=7,views=['Portrait','Match'],
                     head_faces=56136,hairs=164812,version='p234_canthus')
    assert ac.invariants(fixed,copy.deepcopy(fixed))
    for change in (dict(snapshot='moved'),dict(hairs=164811),dict(packed=6),
                   dict(views=['Match','Portrait']),dict(version='p237_caps')):
        with pytest.raises(ValueError):
            ac.invariants(fixed,dict(fixed,**change))
    bad=dict(fixed,head_faces=10)
    with pytest.raises(ValueError):
        ac.invariants(bad,bad)


def test_comparison_requires_real_differences_in_matching_exposures():
    a=np.zeros((132,112,3),'uint16')
    a[:100]=23313
    b=a.copy()
    b[52:54,34:91]=44791
    res=ac.compare_pixels(a,b)
    assert 0.<res['changed_fraction']<.01 and res['peak_code']>0.
    for wrong in [a.copy(),b.astype('uint8'),b[::-1],b[:100]]:
        with pytest.raises(ValueError):
            ac.compare_pixels(a,wrong)
