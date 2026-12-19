import numpy as np
import pytest
from scripts.ocular_lighting import rays,sparsify,calibrate,pick,pack


def test_illuminants_fit_both_eyes_and_omit_missing_training_values():
    rng=np.random.default_rng(71)
    M=rng.uniform(size=(366,9))**4*.03
    goal=M[:,[3,7]]@np.array([[1.,2.,1.6],[3.,3.6,2.]])
    indices=[0,3,7]
    weights=rng.random(366)
    weights[0:45]=0
    a=calibrate(M[:,indices],goal,weights,7.)
    np.testing.assert_allclose(a,[[0,0,0],[1.,2.,1.6],[3.,3.6,2.]],atol=.022)
    goal[:45]=3.
    np.testing.assert_allclose(a,calibrate(M[:,indices],goal,weights,7.),atol=1.e-7)


def test_physical_spectrum_leaves_real_apertures():
    cards=[dict(size=[.012,.084],color=[1.,1.,1.],radiance=9.,interface=1)]*2
    result=pack(cards,np.array([[1.,4.,.9],[0.,0.,.0001]]))
    assert len(result)==1
    assert result[0]['radiance']==4.
    assert min(result[0]['color'])>=.27
    assert cards[0]['radiance']==9.


def test_sparse_light_inversion_does_not_duplicate_twin_panels():
    rng=np.random.default_rng(101)
    f=np.zeros((103,10))
    for j in range(10):
        f[10*j:10*j+10,j]=rng.uniform(size=10)
    f[:,9]=f[:,3]
    target=(.8*f[:,6]+.21*f[:,3])[:,None]*np.array([[1.,1.,.9]])
    indices=sparsify(f,target,np.ones(len(f)),6,.0001)
    assert sorted(indices)==[3,6]


def test_choose_needs_positive_edges_held_and_no_broad_deterioration():
    ideal=dict(held=.8,loss=.82,broad=.76,light=.85,clip=.0001,tint=.09,eye=[.87,.92])
    a=dict(ideal,held=1.,loss=1.,broad=.79,light=1.)
    assert pick([a,dict(ideal,light=1.1),dict(ideal,held=1.1),ideal])==3
    assert pick([a,dict(ideal,broad=1.3)])==0


def test_reverse_ray_table_shapes():
    path=np.array([[0.,2.,1.,2.,0.,0.,0.,0.,-1.,0.,1.],
                   [0.,0.,1.,2.,0.,0.,0.,0.,-1.,0.,1.],
                   [1.,0.,6.,1.,0.,0.,0.,0.,-1.,0.,1.]])
    mode=np.zeros((4,8))
    mode[2,1]=1.
    v=rays(path,mode)
    assert len(v['x'])==1 and len(v['rows'])==2
    assert v['x'][0]==1 and v['y'][0]==2
    assert v['k'].tolist()==[2,0]


def test_proposal_carries_exact_optics_and_tissue_multiplier():
    from scripts.ocular_lighting import carry
    cfg=dict(glasses={'reflectance':.077},optical_scene=dict(detailed={'tips':{}},color_gain={'Iris.R':[.8,1.,1.1]}))
    p=dict(used=dict(panels=[{'size':[.01,.03]}],roughness=.017),surface=dict(reflection=.27,tint=[.6,.9,.7],roughness=.017),
           tissue={'Iris.R':[1.,1.,.9]})
    carry(cfg,p)
    o=cfg['optical_scene']
    assert o['detailed']['window']==p['used']
    assert o['detailed']['optics']['coating']==p['surface'] and 'tips' in o['detailed']
    assert cfg['glasses']['reflectance']==.27
    np.testing.assert_allclose(o['color_gain']['Iris.R'],[.8,1.,.99])
    with pytest.raises(ValueError):
        carry(cfg,dict(p,used={}))


def test_ar_bracket_scales_tissue_and_limits_media():
    from scripts.ocular_lighting import bracket
    panel=dict(roughness=.0195,panels=[{'interface':0,'radiance':3.},{'interface':2,'radiance':4.}])
    lights=[{'radiance':2.,'interface':1}]
    cfg=dict(glasses=dict(reflectance=.076))
    tissue={'Iris.L':[.92,.93,.94],'Sclera.L':[.91,.94,.97]}
    trials=[[.076,1.,0.,.99,1.],[.112,.77,2.,.91,.87]]
    r=bracket(panel,lights,tissue,cfg,trials)
    assert r[0] is None and len(r)==3
    assert r[1]['used']==panel
    assert r[2]['used']['panels'][0]['radiance']<3.
    assert r[2]['used']['panels'][1]['radiance']==4.
    assert r[2]['used']['panels'][2]['radiance']==4.
    assert r[2]['tissue']['Sclera.L'][0]<.91 and r[2]['tissue']['Iris.L'][0]<.92
    assert np.min(r[2]['tissue']['Sclera.L'])>=.76


def test_limit_chromatic_glints_and_check_delta():
    from scripts.ocular_lighting import neutral,confidence
    original=dict(panels=[dict(color=[.27,1.,.28],radiance=1.8,interface=2),dict(color=[.64,.73,1.],radiance=22.,interface=0)])
    result=neutral(original,.68)
    assert min(result['panels'][0]['color'])>=.68
    assert result['panels'][1]['color']==[.68,.73,1.]
    assert original['panels'][0]['color']==[.27,1.,.28]
    weak=dict(held=.9,loss=1.,broad=.79,light=.84,clip=.0001,tint=.08,eye=[1.,.93])
    good=dict(weak,held=.84,loss=.94,light=.76)
    assert confidence([weak,good],0)
    assert not confidence([weak,good],1)
