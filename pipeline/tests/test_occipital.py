import numpy as np
from scripts.occipital import adjust, taper, boundary, profile


def test_posterior_grooming_cannot_affect_frontal_or_camera_visible_strands():
    x=np.array([[7.,14.,-73.],[4.,-34.,-82.],[13.,90.,76.],[4.,-32.,-73.]])
    n=np.array([[0.,0.,-1.],[0.,0.,-1.],[0.,0.,1.],[0.,0.,-1.]])
    p=x[:,None,:]+np.linspace(.0,2.2,5)[None,:,None]*n[:,None,:]
    w=np.full(p.shape[:-1],.04)
    updated,r=adjust(p,w,n,np.array([0.,0.,0.,1.]),np.random.default_rng(2))
    assert np.allclose(updated[:,0],x)
    assert np.allclose(updated[2:],p[2:]) and np.allclose(r[2:],w[2:])
    assert r[1,0]<.039 and np.linalg.norm(updated[1,-1]-x[1])<2.1


def test_fine_transition_at_nape_and_continuity_behind_the_skull():
    h=np.linspace(-10,38,100)
    width,length=taper(h)
    assert np.all(np.diff(width)>=0) and np.all(np.diff(length)>=0)
    assert .16<width[0]<.56 and .20<length[0]<.57
    assert width[-1]==1. and length[-1]==1.
    z=np.array([[.00001,-30.,-80.],[-.00001,-30.,-80.]])
    assert abs(np.diff(boundary(z))[0])<.0001


def test_profile_prefers_a_gradual_barber_fade_to_a_hard_line():
    y,x=np.mgrid[:371,:304]
    scene=lambda s:.14+.52/(1.+np.exp(np.clip(-(y-258.+.001*(x-152)**2)/s,-34,34)))
    blunt=profile(scene(1.3))
    softer=profile(scene(4.75))
    assert softer['relative_peak']<.63*blunt['relative_peak']
    assert softer['transition_px']>2.3*blunt['transition_px']
