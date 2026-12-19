import numpy as np
import pytest
from scripts import lacrimal as l


def test_scleral_seam_detects_vertical_edge_over_fine_noise():
    a=np.full((31,47,3),.175)
    b=a.copy()
    b[:,22:26]+=.075
    c=a.copy()
    c[::2,22:26]+=.075
    c[1::2,22:26]-=.075
    assert l.vertical(b)>l.vertical(c)*3.
    assert l.vertical(a)<.0001
    assert l.measure(a,b)['cost']>l.measure(a,a)['cost']+.004


def test_cartesian_lake_comparison_is_mirrored_by_local_axis_only():
    a=np.zeros((100,260,3))
    a[:,34:39]=.22
    a[:,221:226]=.44
    r,lft=l.regions(a,[[51,50],[208,50]],1.)
    assert r.max()>.20 and np.allclose(2.*r,lft)
    assert r.shape[0]>23 and r.shape[1]>37
    with pytest.raises(ValueError):
        l.regions(a,[[12,28],[202,52]],1.)


def test_both_tissue_contact_and_each_individual_colour_must_survive():
    a=[dict(cost=.071,error=.045,seam=.051),dict(cost=.082,error=.051,seam=.067)]
    b=[dict(cost=.06,error=.041,seam=.031),dict(cost=.071,error=.047,seam=.035)]
    assert l.improved(a,b)
    b[0]['error']=.055
    assert not l.improved(a,b)
    v=dict(regions=1,pixels=2310,widest_break_px=0.,secondary=0.)
    base=dict(v,regions=2,pixels=2133,widest_break_px=2.6)
    def item():
        return dict(choice=1,edge=dict(max_edge_mm=-.068,min_edge_mm=-.085,open_fraction=0.),
                    probes=[dict(views=[base,base]),dict(views=[v,v],cosine=.96,max_mm=.18)])
    proof=dict(R=item(),L=item())
    assert l.connected(proof)
    proof['R']['probes'][1]['views'][0]=base
    assert not l.connected(proof)


def test_physical_grid_varies_reflectance_and_embeds_both_sides():
    options=l.trials()
    assert len(options)>7 and options[0] is None
    for item in options[1:]:
        assert .1<item['canthal']['fold_mm']<.24
        opt=item['lake']
        assert np.asarray(opt['color']).shape==(3,3)
        assert np.asarray(opt['color']).min()>.013
        assert np.all(np.diff(np.asarray(opt['probes'])[:,0])>0)


def test_live_request_with_fractional_pixel_scale_uses_numeric_padding():
    value=l.bounds(np.array([[83.75,67.1],[172.4,122.9]]),.5)
    assert list(value)==[54,47,202,143]
