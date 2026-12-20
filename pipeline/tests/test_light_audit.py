"""Physical scene validation, occlusion controls and consistent source pairs."""
import numpy as np
import pytest
from scripts import light_audit as audit


def test_two_adjacent_measurements_do_not_allow_missing_held_frame():
    data={'checks':{'roof':{'corrected':{'name':'roof_wb'},'absolute':{'name':'roof'}}},
          'control':{'name':'control'}}
    entries=audit.variants({'control':{'name':'control'}},data)
    assert set(entries)=={'pilot/control','held/control','held/roof','held/roof_wb'}
    data['checks']['roof']['absolute']={'name':'roof_wb'}
    with pytest.raises(ValueError):
        audit.variants({},data)
    del data['checks']['roof']['absolute']
    with pytest.raises(ValueError):
        audit.variants({},data)


def test_pair_stats_account_for_16bit_rounding_and_absolute_color():
    a=np.zeros((2,3,3),np.uint16)
    b=a.copy()
    b[0,0,0]=514
    r=audit.difference(a,b)
    assert r['mae']==pytest.approx(2/18)
    assert r['maximum']==2
    assert r['changed_fraction']==pytest.approx(1/6)
    for bad in [a.astype('u1'),a[1:],a[...,0],np.array([])]:
        with pytest.raises(ValueError):
            audit.difference(a,bad)


def test_disallow_studio_promotion_without_both_scenes():
    with pytest.raises(ValueError):
        audit.approval({'passed':True,'views':{'face':{}}})
    with pytest.raises(ValueError):
        audit.approval({'passed':False,'views':{'face':{},'front':{}}})


def test_effects_compare_same_tissue_and_close_on_raw_measurements():
    y={}
    for ambient in ['studio','hdr']:
        for side in ['bare','frame']:
            for tissue in ['constant','skin']:
                gain=2. if ambient=='hdr' else 1.
                glass=(1.65 if ambient=='hdr' else .8) if side=='frame' else 1.
                pigment=(1.02 if tissue=='skin' else 1.)
                y['_'.join([ambient,side,tissue])]=dict(meters={'orbit':gain*glass*pigment})
    z=audit.changes(y,'orbit')
    assert z['light']==pytest.approx(1.)
    assert z['glass']==pytest.approx(np.log2(1.65))
    assert z['pigment']==pytest.approx(np.log2(1.02))
    assert z['joint']==pytest.approx(np.log2(2.*1.65/.8))
    with pytest.raises(ValueError):
        audit.changes(dict(y,hdr_frame_skin=dict(meters={'orbit':0.})),'orbit')
