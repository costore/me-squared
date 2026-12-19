import numpy as np
from scripts.regions import srgb


def test_patchwise_probe_solver_recovers_compact_key_and_fill_and_sensor_curve():
    from scripts.transport import recover_lights,compare
    rng=np.random.default_rng(17)
    h,w=122,138
    y,x=np.mgrid[:h,:w]
    grain=rng.normal(0,.008,(h,w,3))
    base=np.array([.5,.33,.27])*(1.+.61*np.sin(x/33.)+.14*np.cos(y/9.))[:,:,None]
    fields=[]
    for i in range(9):
        occ=np.exp(-((x-y*(i-3)*.18-49.)/4.)**2)
        field=base*(.61-.37*occ+.18*np.sin(y*.064+2*i+.3*np.cos(.05*x)))[:,:,None]
        fields.append(field+grain)
    a=np.clip(np.stack(fields,-1),.0,.90)
    gains=np.array([.37,0,0.,0.,.8,0,0,.24,0])
    target=np.clip(srgb(a@gains),0,1)**(1./.865)
    target[:4]=1.
    cfg=dict(gamma=[.77,.865,1.04],max_lights=3,capture_exposure=0.,budget=22000,
             bands=[1.7,5.4],contrast_gain=1.4,power_penalty=.0000004,color_penalty=.0023)
    out,records=recover_lights(a,target,np.ones((h,w)),np.ones((h,w)),cfg)
    assert out['gamma']==.865
    assert np.count_nonzero(out['gains'].max(0))<=3
    np.testing.assert_allclose(out['gains'].mean(axis=0),gains,atol=.009)
    held=(x//7+3*(y//7))%9==2
    # Even the true lights cannot fit the saturated strip deliberately added above.
    oracle=compare(target,np.clip(srgb(a@gains),0,1)**(1./.865),held,held,cfg['bands'],cfg['contrast_gain'])
    assert out['error']<oracle['error']+.001 and all(o['held_out']>30 for o in records)


def test_band_objective_prefers_correct_penumbra_with_mild_luminance_bias():
    from scripts.transport import compare
    y,x=np.mgrid[0:112,0:160]
    y0=.6-.25*np.exp(-((y-.32*x-32.)/3.)**2)
    a=np.repeat(y0[:,:,None],3,axis=2)
    c=compare(a,a*.961,np.ones(y0.shape),np.ones(y0.shape),[1.8,6.],1.35)
    d=compare(a,np.roll(a,9,axis=0),np.ones(y0.shape),np.ones(y0.shape),[1.8,6.],1.35)
    assert c['error']<d['error']
    assert c['contrast']<d['contrast']*.12
