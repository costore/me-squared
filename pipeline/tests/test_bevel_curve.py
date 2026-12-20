"""Check a physical change in the polish profile and the fixed seating line."""
import numpy as np
import pytest
from scripts import bevel_curve as bc
from scripts import bevel,frame_section


def section(n=160):
    theta=np.arange(n)*2*np.pi/n
    p=np.stack([26*np.cos(theta),22*np.sin(theta),2.1*np.cos(theta)**2],1)
    r=.43+.067*np.cos(theta)
    l=bevel.ribbon(p,r,.47+.052*np.sin(theta),.48)[0].reshape(n,13,3)
    return p,l


def test_curve_changes_only_the_local_profile_and_keeps_contact_line():
    p,old=section()
    zero=np.zeros((len(p),3))
    new=bc.alter(p,old,zero)
    np.testing.assert_allclose(new,old,rtol=0.,atol=1.e-13)
    opt=zero.copy()
    opt[:68,0]=.21
    v=bc.alter(p,old,opt)
    np.testing.assert_allclose(v[68:],old[68:],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(v[:,3],old[:,3],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(v[0,:,2],old[0,:,2])
    assert np.linalg.norm(v[20,9]-old[20,9])>.07
    direction=frame_section.inside(p)
    assert np.allclose(np.sum((old-v)[:,:,:2]*direction[:,None,[1,0]]*[1,-1],axis=-1),0.)


def test_gauge_and_curvature_are_independent_of_orientation():
    p,v=section()
    controls=np.tile([.094,-.136,.041],(len(p),1))
    q=bc.alter(p,v,controls)
    np.testing.assert_allclose(bc.alter(p[::-1],v[::-1],controls)[::-1],q)
    assert frame_section.measure(v,v,v,q)['safe']
    p2=v[:,3]
    u=bc.alter(p,v,np.tile([0.,.16,0.],(len(p),1)))
    np.testing.assert_allclose(np.linalg.norm(u-p2[:,None],axis=-1),np.linalg.norm(v-p2[:,None],axis=-1))
    s=bc.alter(p,v,np.tile([0.,0.,.064],(len(p),1)))
    np.testing.assert_allclose(s[:,[3,9]],v[:,[3,9]],atol=1e-11)
    assert np.all(s[:,6,2]>v[:,6,2])


@pytest.mark.parametrize('invalid',[[1.,0.,0.],[0.,np.nan,0.],[0.,.75,0.],[0.,0.,-.3]])
def test_no_folds_or_ambiguous_direction(invalid):
    p,v=section()
    with pytest.raises(ValueError):
        bc.alter(p,v,np.tile(invalid,(len(p),1)))
    with pytest.raises(ValueError):
        bc.alter(p,v[:,:7,:],np.zeros((len(p),3)))


def test_recessed_fillets_remain_mounted_even_when_their_front_is_thin():
    p,v=section()
    # On the upper arc some zones have effectively no visible trim.
    lip=bevel.ribbon(p,np.full(len(p),.45),np.full(len(p),.049),.5)[0].reshape(-1,13,3)
    fixed=bc.alter(p,lip,np.tile([.275,-.17,.053],(len(p),1)))
    np.testing.assert_allclose(fixed,lip,rtol=0,atol=1.e-13)
    with pytest.raises(ValueError):
        bc.alter(p,np.repeat(v[:,3:4],13,axis=1),np.zeros((len(p),3)))
