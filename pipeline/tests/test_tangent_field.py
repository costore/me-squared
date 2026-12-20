import pytest
import numpy as np
from scripts import tangent_field as t


def grid(shear=.036):
    y,x=np.mgrid[0:23,0:29].astype('f')
    xyz=np.dstack([x*.09+y*shear,-y*.11,x*0.])
    screen=xyz[:,:,:2]*[4.,-4.]
    return xyz,screen


def test_tangent_lift_recovers_metric_gradient_across_uv_shear():
    for s in (0.,.049,-.03):
        p,xy=grid(s)
        f=t.jacobian(p,xy,np.ones(p.shape[:2],bool))
        assert np.allclose(f[1:-1,1:-1],[[4.,0.],[0.,-4.]],atol=2e-5)
        # The x,y components of a normal have the opposite sign to the slope.
        derivative=t.lift(np.array([.2,-.4]),f)
        assert np.allclose(derivative[1:-1,1:-1],[-.8,-1.6],atol=1.e-5)


def test_jacobian_cuts_invalid_geometry_and_unreliable_visibility():
    p,s=grid()
    use=np.ones(p.shape[:2],bool);use[12,10]=False
    s[10,5]+=90
    p[5,5]+=1.
    f=t.jacobian(p,s,use)
    assert np.all(f[12,9:12]==0.)
    assert np.all(f[10,4]==0.) and np.all(f[5,4]==0.)
    assert np.all(f[0]==0.) and np.all(f[2,2].diagonal()!=0.)


def test_decomposition_preserves_pigment_hue_and_is_masked():
    _,xy=grid()
    base=np.exp(.11*np.sin(xy[:,:,0]*4.67))[:,:,None]*np.array([.36,.18,.095])
    w=np.ones(base.shape[:2],'f')
    w[:4,:]=0.
    pure=t.extract(base,w,2.1)
    changed=base*np.exp(-pure[:,:,None])
    assert np.allclose(base[:4],changed[:4])
    assert np.allclose(changed[:,:,0]/changed[:,:,1],2.)
    assert np.std(changed[6:,:,0])<np.std(base[6:,:,0])
    assert np.max(abs(t.extract(base*0.+.2,w,2.1)))<1.e-6
    dark=base.copy()
    dark[5:,12,1]*=.36
    assert abs(t.extract(dark,w,2.1)[11,12])<abs(pure[11,12])*.25


def test_displacement_reorientation_keeps_prior_and_sign():
    n=np.zeros((7,9,3));n[:,:,-1]=1.
    d=n.copy();d[...,0]=.21;d/=np.linalg.norm(d,axis=2)[:,:,None]
    update=t.combine(n,d,.78)
    assert np.allclose(update[:,:,0]/update[:,:,2],.21*.78)
    assert np.allclose(np.linalg.norm(update,axis=2),1.)
    assert np.allclose(t.combine(d,n,.4),d)
    assert np.allclose(t.combine(d,d,0.),d)
    with pytest.raises(ValueError):
        t.combine(-n,d,1.)


def test_probe_shift_is_calibrated_in_normal_units():
    # Warp one normal-map XY component by delta, packed to the [0,1] range.
    settings=t.calibration(.12)
    q=np.array([item['shift'] for item in settings])
    assert len(settings)==6 and np.all(q[:2]==0.)
    jac=np.array([[.72,.31],[-.1,.27]])
    fixture=(q@jac+.7).reshape(len(settings),1,2)
    response=t.directional(fixture,.12)
    assert np.allclose(response[0],jac.T)
    with pytest.raises(ValueError):
        t.directional(fixture[:-1],.12)


def test_low_signal_is_not_transferred_to_the_map():
    numerator=np.array([0.,.001,.03,.038])
    denominator=np.array([0.,.005,.035,.038])
    q=t.reliability(numerator,denominator)
    assert q[0]==q[1]==0. and q[2]>.5 and q[3]==1.


def test_only_shading_changes_sign_when_the_light_moves():
    _,screen=grid()
    diffuse=.51+.03*np.sin(3.7*screen[:,:,1])
    angular=.03*np.cos(4.12*screen[:,:,0])
    baked=t.raking(diffuse+angular,diffuse+angular)
    physical=t.raking(diffuse+angular,diffuse-angular)
    assert baked['correlation']>.9999
    assert physical['correlation']<.71
    assert physical['opposed']>baked['opposed']+.002
    with pytest.raises(ValueError):
        t.raking(diffuse[:-1],diffuse)


def test_selection_protects_perceptual_quality_and_requires_physical_evidence():
    def row(train,held,rake=.8,mean=.003):
        return dict(train=train,held=held,correlation=rake,mean=mean,clip=0.,
                    power=.023,local=.011,detail=.016,opposed=.04)
    rows=[row(.18,.16,.94),row(.13,.23),row(.12,.12,.942),row(.1,.11,.77,.019),
          row(.157,.153,.79)]
    assert t.select(rows)==4
    assert t.select(rows[:-1])==0


def test_full_photo_confirmation_requires_a_new_render_with_less_error():
    opt=t.GATES
    old={'mae':.034,'power':.052,'profile':.135,'detail':.021}
    good=dict(old,mae=.032,detail=.019,profile=.108)
    assert t.improved(old,good,opt)
    assert not t.improved(old,old,opt)
    assert not t.improved(old,dict(good,mae=.04),opt)
    assert not t.improved(old,dict(good,power=.031),opt)


def test_high_frequency_change_is_scored_after_appearance_and_relight_calibration():
    from scripts.pipeline import plan
    rows={s.label:s for s in plan()}
    assert list(rows).index('codes')<list(rows).index('tangent_field')<list(rows).index('studio')
    keys={p.name for p in rows['tangent_field'].files}
    assert {'tangent_field.py','probe_transfer.py','microrelief.py','slope_stereo.py',
            'tangent-field.json','crosslight.json'}<=keys
