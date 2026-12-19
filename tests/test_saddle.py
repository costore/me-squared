import numpy as np
import pytest
from scripts.camera import Camera
from scripts import saddle


class Parabola:
    def distance(self,v):
        x,y,z=np.moveaxis(v,-1,0)
        n=np.stack([.07*x,.06*y,np.ones_like(z)],axis=-1)
        n/=np.linalg.norm(n,axis=-1,keepdims=True)
        return (z+.035*x*x+.03*y*y)*n[...,2],n


def test_contact_conforms_to_curvature_and_avoids_intersection():
    surf=Parabola()
    v,f,under=saddle.shell(surf,np.zeros(3),np.array([0.,0.,1.]),np.array([0.,-1.,0.]),
                           length=11.7,width=5.3,thickness=1.48,offset=.027)
    gap,_=surf.distance(v)
    assert gap.min()>=.022
    assert np.percentile(gap[under],95)<.08
    assert gap.max()>1.4 and gap.max()<1.65
    assert np.ptp(v[:,1])>11
    assert len(f)>1200
    assert saddle.volume(v,f)>0.
    from collections import Counter
    edges=Counter(tuple(sorted((a,b))) for p in f for a,b in zip(p,np.roll(p,1)))
    assert set(edges.values())=={2}


def test_air_gap_excess_or_degeneracy_rejected():
    for dims in ((11.,0.,.5,.03),(11.,3.,.55,-1.),(11.,3.,.6,.8)):
        with pytest.raises(ValueError):
            saddle.shell(Parabola(),np.zeros(3),np.array([0.,0.,1.]),np.array([0.,1.,0.]),*dims)


def test_arm_start_and_end_lock_on_actual_mount():
    cam=Camera(400,400,[0.,0.,0.,0.,0.,0.,365.])
    a,b=np.array([11.,9.,83.]),np.array([12.,2.,79.])
    p=saddle.arm(cam,a,b,[[219,186],[222,187],[218,191]])
    assert np.allclose(p[0],a) and np.allclose(p[-1],b)
    assert np.linalg.norm(cam.project(p)-[222,187],axis=1).min()<.23
    assert np.linalg.norm(np.diff(p,axis=0),axis=1).max()<.46


@pytest.mark.portrait_data
def test_target_is_specific_to_reference_digest():
    assert not saddle.target({'row':{'sha256':'0'*64}})
    assert saddle.target({'row':{'sha256':saddle.PINS['sha256']}})[0]['screw_px'][0]<650.


def test_hardware_must_be_behind_lens_and_off_skin():
    good=dict(inner_gap_mm=.025,contact_p90_mm=.049,hardware_gap_mm=1.55,
              glass_gap_mm=.61,pin_error_px=.156)
    assert saddle.verify(good)
    for key,value in [('glass_gap_mm',-.2),('contact_p90_mm',.45),('pin_error_px',7.),
                      ('hardware_gap_mm',-.1),('inner_gap_mm',-.2)]:
        assert not saddle.verify(dict(good,**{key:value}))


def test_weld_fit_preserves_far_end_and_prefers_smallest_safe_setting():
    line=np.zeros((41,3))
    line[:,2]=np.linspace(1.,15.,len(line))
    shifts=saddle.seating_trials(line,'R')
    assert np.allclose(shifts[0],line)
    assert any(p[0,0]>.22 and p[0,2]<.89 for p in shifts)
    assert all(np.array_equal(x[14:],line[14:]) for x in shifts)
    assert all(a[0,0]==-b[0,0] for a,b in zip(shifts,saddle.seating_trials(line,'L')))
    assert all(saddle.safe_contact(*x)==expected for x,expected in
               [((0,3,4,0),True),((1,4,4,0),False),((0,0,1,0),False),((0,2,3,5),False)])
