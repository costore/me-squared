import numpy as np
import pytest
from scripts import shaft_density as sd


def test_coverage_predicts_real_light_loss_and_resolves_overlap_without_going_negative():
    grid=np.mgrid[-6:10,-6:9].transpose(1,2,0)[:,:,::-1].copy()
    x=np.array([[[0.,0.],[.0,7.]],[[0.,0.],[4.,6.]]])
    r=np.ones((2,2))*.22
    mat=sd.footprint(x,r,grid,1.)
    fractions=sd.visible(mat,np.ones(2)).reshape(grid.shape[:2])
    assert fractions[6,6]>fractions[6,4]>fractions[6,0]
    assert fractions[9,6]>fractions[9,4] and fractions.max()<.8
    assert np.array_equal(sd.visible(mat,np.zeros(2)),np.zeros(grid.shape[0]*grid.shape[1]))
    assert np.all(sd.visible(mat,np.ones(2)*15.)<=1.)
    with pytest.raises(ValueError):
        sd.footprint(x,-r,grid,1.)


def test_dense_lateral_fit_distinguishes_foreground_and_neighbour_inference():
    grid=np.mgrid[:74,:18].transpose(1,2,0)[:,:,::-1].copy()
    x=np.array([[[2.,21.],[11.,26.]],[[2.,39.],[11.,41.]],[[2.,59.],[11.,59.]]])
    r=np.full((3,2),.24)
    M=sd.footprint(x,r,grid,.86)
    observed=sd.visible(M,np.array([1.19,.115,1.]))
    weight=np.ones_like(observed)
    weight[53*18:]=0.
    expected=np.array([.86,.68,.56])
    fit=sd.fit(M,observed,weight,expected,.017)
    assert fit[0]>1. and fit[1]<.37 and abs(fit[2]-.56)<.006
    observed[weight==0.]=0.
    assert np.max(abs(sd.fit(M,observed,weight,expected,.017)-fit))<.00001


def test_facet_weights_do_not_reactivate_hidden_density_or_move_a_follicle():
    pts=np.zeros((4,11,3))
    data=dict(positions=pts,radii=np.full((4,11),.04),rank=np.array([.5,.6,.7,.8]),
             observed=np.array([True,True,False,False]),side=np.array([-1,-1,-1,1]))
    keys=np.array([1,2])
    result=sd.assign(data,keys,np.array([1.11,.13]),.28)
    assert np.array_equal(data['positions'],result['positions'])
    assert np.allclose(result['radii'][[0,3]],data['radii'][[0,3]])
    assert result['radii'][1,0]>.04 and result['rank'][2]>1. and data['rank'][2]<1.


def test_holdout_cannot_steer_selection_or_conceal_one_bad_temporal_region():
    from scripts.revision import edits
    a=dict(loss=.15,patch=.05)
    b=dict(loss=.142,patch=.049)
    bad=dict(loss=.105,patch=.069)
    items=[dict(fit=[a,a]),dict(fit=[bad,b]),dict(fit=[b,b])]
    assert sd.pick(items)==2
    assert not sd.improved([a,a],[bad,b],'held')
    assert not sd.improved([a,a],[a,a],'held')
    assert sd.improved([a,a],[b,b],'fit')
    assert edits(dict(native={'diameter':{}}))==['diameter']
