import numpy as np
import pytest


def test_ridge_tracer_rejects_edges_and_flat_patches():
    from scripts.filament_fit import highlights
    y,x=np.mgrid[:55,:80]
    data=.32+.34*(x>14)+.18*np.exp(-.5*((x-42)/.78)**2)
    data-=.25*np.exp(-.5*((x-62)/.67)**2)
    score,direction=highlights(data.astype('f'),np.ones_like(x,'f'),1.)
    assert score[:,40:45].max()>.084
    assert score[:,:30].max()<.008 and score[:,58:].max()<.01
    vec=direction[20,42]
    assert abs(vec[0])<.09 and abs(vec[1])>.92


def test_short_lines_sorted_and_separated_along_orientation():
    from scripts.filament_fit import maxima
    score=np.zeros((26,54),'f')
    score[[4,6,20,20],[8,8,8,16]]=[.135,.159,.215,.286]
    field=np.zeros((*score.shape,2),'f')
    field[:,:,1]=1.
    xy= maxima(score,field,6,.048,1.)
    assert len(xy)==3
    assert np.allclose(xy,[[16,20],[8,20],[8,6]])
    assert len(maxima(score,field,2,.22,1.))==1
    assert maxima(score,field,1,.33,1.).shape==(0,2)


def test_line_support_runs_in_both_directions_and_respects_masks():
    from scripts.filament_fit import highlights
    y,x=np.mgrid[:64,:64]
    src=.35+.31*np.exp(-.5*((x-y)/.9)**2)
    support=np.ones_like(x,'f')
    support[:28]=0.
    score,direction=highlights(src.astype('f'),support,1.)
    assert score[:28].max()==0. and score[39,39]>.14
    assert np.dot(direction[39,39],[2**-.5,2**-.5])**2>.98


def test_random_thinning_preserves_unseen_guides_and_reduces_dense_ends():
    from scripts.filament_fit import thin
    count=1500
    coverage=np.r_[np.ones(count),np.zeros(count)]
    change=np.full(2*count,.36)
    keep=thin(coverage,change,np.full_like(change,.5),np.random.default_rng(395))
    assert keep.dtype==bool and keep[count:].all() and .31<keep[:count].mean()<.42


def test_groom_statistic_rewards_texture_and_local_brightness_match():
    from scripts.filament_fit import compare
    rng=np.random.default_rng(64)
    observed=rng.uniform(.23,.55,(125,148)).astype('f')
    mask=np.ones_like(observed,dtype=bool)
    good=compare(observed,observed,mask,1.)
    under=compare(observed,observed*.7,mask,1.)
    off=compare(observed,np.roll(observed,1,axis=0),mask,1.)
    assert good['cost']<1.e-4 and under['cost']>.1 and off['cost']>.01
    with pytest.raises(ValueError):
        compare(observed,observed,np.zeros_like(mask),1.)
