import numpy as np


def test_profiles_find_subpixel_frame_shift_and_inside_roll():
    from scripts.bevel import assess
    t=np.linspace(-10.,10.,81)[None]
    def band(x,w):
        return .59-.53*np.exp(-((t-x)/w)**4)+.24*np.exp(-((t-x-3.81)/1.66)**2)
    a=assess(np.repeat(band(.64,2.0),32,0),t[0],1.)
    b=assess(np.repeat(band(-.21,2.08),32,0),t[0],1.)
    assert .64<np.median(a['center']-b['center'])<1.1
    assert np.all(a['width']<b['width']) and np.all(a['width']>2.7)
    assert np.mean(a['roll'])>.11


def test_bevel_follows_the_actual_ring_with_inward_normal_and_closed_edge_loop():
    from scripts.bevel import ribbon
    a=np.linspace(0,2*np.pi,120,endpoint=False)
    for sign in [-1,1]:
        center=np.column_stack([23.*np.cos(a),sign*19.*np.sin(a),np.zeros_like(a)])
        pts,quads,upper=ribbon(center,np.ones(len(a))*.39,.57,.45)
        d=(pts[quads[upper]]).mean(1)
        b=pts[quads[upper]]
        n=np.cross(b[:,1]-b[:,0],b[:,3]-b[:,0])
        assert np.all(n[:,2]>0.) and np.all((n[:,:2]*d[:,:2]).sum(1)<0.)
        edges=np.sort(np.stack([quads,np.roll(quads,1,axis=1)],2).reshape(-1,2),axis=1)
        assert (np.unique(edges,axis=0,return_counts=True)[1]==2).all()
        assert len(quads)==len(pts)


def test_variable_cross_section_preserves_the_lower_reflection_and_dark_upper_wire():
    from scripts.inlay import solve
    t=np.arange(-10.,10.25,.25)
    y=.51-.46*np.exp(-(t/2.35)**4)
    old=np.tile(y,(90,1))
    new=old.copy(); new+=.31*np.exp(-((t-3.1)/1.7)**2)
    normal=np.array([[0.,-1.]]*45+[[0.,1.]]*45)
    goal=old+(new-old)*np.repeat([.84,.13],45)[:,None]
    alpha=solve(old,new,goal,normal,np.array([1.,.13,.36]))
    assert .67<alpha[20]<1. and alpha[65]<.27
    assert np.abs(np.diff(alpha)).max()<.18
