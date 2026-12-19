import numpy as np
import pytest
from scripts.skin_relief import integrate,orient,fields,patches,synthesize


def test_integration_recovers_a_known_dimple_and_selects_the_vertical_axis():
    y,x=np.mgrid[-71:72,-79:80]*.052
    surface=.008*np.cos(x*14.)*np.sin(y*9.)-.031*np.exp(-x*x/.022-y*y/.023)
    v,u=np.gradient(surface,.052)
    n=np.stack([-u,v,np.ones_like(u)],2)
    n/=np.linalg.norm(n,axis=2,keepdims=True)
    height,stats=integrate(n,.052,.325,.018)
    assert stats['v_sign']==-1 and stats['coherence']>.93
    assert np.corrcoef(surface[14:-14,14:-14].ravel(),height[14:-14,14:-14].ravel())[0,1]>.975
    assert height[71,79]<-.019


def test_isotropic_input_has_a_finite_identity_response():
    n=np.zeros((32,41,3),'f')
    n[:,:,2]=1.
    h,stats=integrate(n,.04,.3,.02)
    assert np.isfinite(h).all() and np.max(abs(h))<1.e-9
    assert stats['coherence']==0.


def test_oriented_patch_axes_are_orthonormal_and_preserve_selected_gradient():
    rng=np.random.default_rng(17)
    n=rng.normal(size=(251,3))
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    a=np.linspace(-1.29,1.42,len(n))
    t,b=orient(n,a)
    assert np.allclose(np.cross(t,b),n)
    assert np.allclose(np.sum(t*b,axis=1),0.,atol=1.e-7)
    t,b=orient(np.array([[0.,0.,1.],[0.,1.,0.]]),np.array([np.pi*.5,0.]))
    assert np.allclose(t[0],[0.,1.,0.])
    assert np.allclose(np.linalg.norm(b,axis=1),1.)


def test_overlap_add_is_continuous_on_cell_borders_and_equal_points_share_height():
    rng=np.random.default_rng(580)
    source=rng.standard_normal((4,180,184)).astype('f')*.004
    axes=np.zeros((4,4,4,10),'f')
    axes[:,:,:,0]=13.4
    axes[:,:,:,4]=13.4
    axes[:,:,:,6:8]=rng.uniform(71,101,(4,4,4,2))
    axes[:,:,:,8]=rng.integers(0,4,(4,4,4))
    axes[:,:,:,9]=1.
    x=np.array([[1.999991,2.27,1.09],[2.000009,2.27,1.09],[1.999991,2.27,1.09]],'f')
    h=synthesize(x,np.zeros(3,'f'),1.,axes,source)
    assert abs(h[0]-h[1])<.000015
    assert h[0]==h[2] and abs(h[0])>1.e-7


@pytest.mark.mold_data
def test_public_molds_are_verified_and_no_source_color_is_imported():
    spec=patches()
    array,details=fields(spec)
    assert array.shape[0]==len(details)==4
    for row in details:
        assert row['coherence']>.64 and row['v_sign']==-1
        assert .002<row['rms_mm']<.031
    assert np.isfinite(array).all()


def test_photo_structure_follows_oriented_ridges_and_ignores_uniform_color():
    from scripts.skin_relief import direction
    y,x=np.mgrid[:172,:184]
    horizon=direction(.6+.082*np.cos(y*.82))
    vertical=direction(.6+.082*np.cos(x*.72))
    assert np.median(horizon[20:-20,20:-20,0])<-.8
    assert np.median(vertical[20:-20,20:-20,0])>.8
    assert np.max(abs(direction(np.full_like(horizon[:,:,0],.5))))<1.e-5


@pytest.mark.mold_data
def test_orientation_atlas_uses_no_colors_and_patches_cannot_escape_measured_boundaries():
    from scripts.skin_relief import lattice,OPT
    y,x=np.mgrid[-8:9,-8:9]
    p=np.stack([x,y,x*.0+85.],-1).reshape(-1,3)
    normals=np.broadcast_to([0.,0.,1.],p.shape)
    gradient=normals[:,:2]*.0
    bank,stats=fields(patches())
    o,axes,count=lattice(p,normals,gradient,stats,bank.shape,OPT)
    assert 0<count<len(axes.ravel())
    active=axes[axes[:,:,:,9]>0.]
    assert not np.any(~np.isfinite(active))
    for ix,w in [(0,bank.shape[2]),(3,bank.shape[1])]:
        bound=np.sum(abs(active[:,ix:ix+3]),1)*OPT['patch_step_mm']
        assert np.min(active[:,6+ix//3]-bound)>.04
        assert np.max(active[:,6+ix//3]+bound)<w-1
    z=synthesize(p,o,OPT['patch_step_mm'],axes,bank)
    assert .001<z.std()<.025


def test_relief_attribution_follows_the_final_material():
    from scripts.credits import notice
    controls=dict(material=dict(epidermis=dict(detail=dict(molds=True))))
    citation=notice(controls)
    assert 'Haro' in citation and 'Guenter' in citation and 'Rendering of Fine Scale' in citation
    assert 'Haro' not in notice(dict(material={}))


def test_preexisting_lip_topology_and_unseen_interiors_are_not_resurfaced():
    from scripts.skin_relief import influence
    points=np.array([[0.,-21.,87.],[16.,6.,106.],[36.,16.,82.],[23.,64.,84.],[30.,34.,94.],[0.,0.,-54.]])
    gain=influence(points,np.array([1.,0.,0.,0.,0.,0.]),[0.,1.,1.,1.,1.,0.])
    assert gain[0]==gain[-1]==0. and np.all(gain>=0.)
    assert gain[1]>gain[3]>gain[4] and gain[2]>.82


def test_scale_normal_combination_keeps_hemisphere_and_negative_hollows():
    from scripts.skin_relief import combine
    rng=np.random.default_rng(92)
    n=rng.normal(0.,.091,(140,3))
    n[:,2]=1.
    old=np.array([[.007,0.,.999975]]*len(n))
    t=combine(n,old,np.repeat([1.,0.],70),1.23)
    assert np.allclose(np.linalg.norm(t,axis=1),1.,atol=1.e-6)
    assert (t[:,2]>.83).all()
    assert np.mean((t[:70,0]-.007)*n[:70,0])>0.
    assert np.max(abs(t[70:]-old[70:]))<.000012
