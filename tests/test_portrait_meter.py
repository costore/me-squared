import copy
import numpy as np
import pytest
from scripts import portrait_meter as meter


def panels():
    return [dict(location=[-.32+i*.143,-.735,.064+i*.01],size=[.1,.088],score=8.-.6*i)
            for i in range(5)]


def test_bank_sums_to_a_portrait_not_25_superimposed_portraits():
    plan=meter.arrange(panels())
    assert list(plan)==['Softbox','Bounce','Strip','Kicker','Eye']
    names=[]
    for key,rows in plan.items():
        assert len(rows)>1 and all(r['role']==key for r in rows)
        assert min(r['watt'] for r in rows)>0.
        names.extend(r['code'] for r in rows)
        assert sum(r['probe_watt'] for r in rows)==pytest.approx(np.mean([r['watt'] for r in rows]))
    assert len(names)==len(set(names))
    assert len(plan['Eye'])==5
    with pytest.raises(ValueError):
        meter.arrange([])


def test_decode_produces_a_four_light_studio_and_independent_cornea():
    plan=meter.arrange(panels())
    chosen=[rows[0] for rows in plan.values()]
    anchor={'name':'spec','bank':{'rows':2},'lights':{'old':1},'distance':.62}
    state=copy.deepcopy((anchor,chosen))
    gain=np.ones((5,3))*.94
    gain[:,1]*=.89
    out=meter.decode(anchor,chosen,gain,'AgX - Medium High Contrast','trial')
    assert (anchor,chosen)==state
    assert out['name']=='trial' and not out.get('bank') and out['distance']==.62
    assert out['look']=='AgX - Medium High Contrast'
    assert out['eyelight']['location']==chosen[-1]['xyz']
    assert len(out['lights'])==4
    for i,lamp in enumerate(chosen):
        if lamp['role']=='Eye':
            light=out['eyelight']
            power,color=light['power'],light['color']
        else:
            xyz,size,power,color=out['lights'][lamp['role']]
            assert size==lamp['size']
        assert max(color)<=1.
        np.testing.assert_allclose(power*np.array(color),gain[i]*lamp['watt']*lamp['color'])
    with pytest.raises(ValueError):
        meter.decode(anchor,chosen,-gain,out['look'],'test')


def test_display_lut_interpolation_and_derivative():
    n=21
    x=meter.nodes(n)
    assert x[0]==0. and x[-1]>=3. and np.all(np.diff(x)>0.)
    pts=np.stack(np.meshgrid(x,x,x,indexing='ij'),axis=-1)
    m=np.array([[.2,.05,.1],[.1,.5,.09],[.8,.2,.3]])
    lut=pts@m
    rng=np.random.default_rng(71)
    a=rng.uniform(.001,1.3,(3,77,3))
    value,J=meter.display(a,lut,gradient=True)
    np.testing.assert_allclose(value,a@m,atol=1.e-6)
    v=rng.standard_normal(a.shape)
    h=1.e-6
    grad=(meter.display(a+h*v,lut)-meter.display(a-h*v,lut))/(2*h)
    np.testing.assert_allclose(grad,np.einsum('...ij,...j->...i',J,v),rtol=1.e-6,atol=1.e-7)
    assert np.isfinite(meter.display(np.array([[-.2,.0,20.]]),lut)).all()
    with pytest.raises(ValueError):
        meter.display(np.array([[np.nan,0,0]]),lut)


def test_illumination_receipt_tracks_fixed_group_and_lut_shape(tmp_path):
    from scripts.common import write,digest
    import cv2 as cv
    plan=meter.arrange(panels())
    choices=[row for role in plan.values() for row in role]
    settings=dict(meter.OPT,grid=17,looks=['AgX - High Contrast'])
    doc=meter.record(choices,dict(name='a'),[400,566],'mesh1',settings)
    assert doc['sources']['Fixed'] is None and doc['sources']['Ambient']=='WORLD'
    assert all(row['code'] in doc['sources'] for row in choices)
    write(tmp_path/'spec.json',doc)
    img=np.zeros((17,17*17,3),'uint16')
    img[0,0,0]=65535
    cv.imwrite(str(tmp_path/'view_0.png'),img)
    receipt={'spec':digest(tmp_path/'spec.json'),'lut':[digest(tmp_path/'view_0.png')]}
    write(tmp_path/'display.json',receipt)
    z=meter.responses(tmp_path)
    assert z[0][-1,0,0,2]==1. and z[0][0,0,0,2]==0.
    img[1,0,1]=9
    cv.imwrite(str(tmp_path/'view_0.png'),img)
    with pytest.raises(ValueError):
        meter.responses(tmp_path)


def toy():
    n=19
    grid=meter.nodes(n)
    pts=np.stack(np.meshgrid(grid,grid,grid,indexing='ij'),axis=-1)
    lut=pts/(pts+.6)
    rng=np.random.default_rng(723)
    f=rng.uniform(.01,.32,(97,3,5))
    w=rng.uniform(.2,1.0,97)
    x=np.ones((5,3))
    x[0]*=.68
    x[1]*=1.23
    base=np.full((97,3),.038)
    target=meter.display(base+np.einsum('nck,kc->nc',f,x),lut)
    return dict(field=f,base=base,target=target,weight=w,lut=lut)


def test_radiometric_objective_gradient_and_held_support():
    pack=toy()
    seed=np.random.default_rng(751)
    x=seed.uniform(.75,1.15,(5,3))
    pack['weight'][::2]=0.
    work=meter.objective(pack)
    val,g=work(x.ravel())
    p=seed.normal(size=g.shape)
    h=1.e-6
    approx=(work(x.ravel()+h*p)[0]-work(x.ravel()-h*p)[0])/(2.*h)
    assert np.isclose(g@p,approx,atol=1.e-9)
    pack['target'][::2]*=.4
    assert np.isclose(meter.objective(pack)(x.ravel())[0],val)
    sol=meter.tune(pack,np.ones_like(x))
    assert sol['loss']<sol['initial']*.70
    assert sol['factor'][0].mean()<.89 and sol['factor'][1].mean()>1.09


def test_shortlist_rejects_same_direction_key_and_fill():
    plan=meter.arrange(panels())
    data=toy()
    rng=np.random.default_rng(112)
    lamps=[r for rows in plan.values() for r in rows]
    data['field']=rng.uniform(.008,.22,(97,3,len(lamps)))
    rows=meter.shortlist(data,lamps,5)
    assert len(rows)==5
    assert len(set(tuple(t['ids']) for t in rows))==5
    for row in rows:
        a,b,c,d,e=[lamps[i] for i in row['ids']]
        assert a['xyz'][0]*b['xyz'][0]<0. and e['role']=='Eye'
        assert np.isfinite(row['start']).all()


def test_sampling_has_real_gap_to_holdout_and_is_repeatable():
    config=dict(meter.SOLVE,fit=631,test=539,tile_px=32,pad_px=9,weights={'skin':1.,'ear':.7})
    mask=np.ones((234,185),bool)
    masks=dict(skin=mask,ear=(np.arange(mask.size).reshape(mask.shape)%3==0))
    samples=meter.points(masks,1.,config)
    repeated=meter.points(masks,1.,config)
    assert len(samples)==2
    for part,b in zip(samples,repeated,strict=True):
        assert np.array_equal(part['xy'],b['xy'])
        assert np.isclose(part['weight'].sum(),1.)
    assert samples[0]['xy'].shape==(631,2)
    from scipy.spatial import cKDTree
    dist=cKDTree(samples[0]['xy']).query(samples[1]['xy'])[0]
    assert dist.min()>15. and len(dist)==539


def test_stationary_solver_chooses_without_peeking_at_validation():
    train=toy()
    val=toy()
    src=np.random.default_rng(234)
    lamps=[g for rows in meter.arrange(panels()).values() for g in rows]
    for k in [train,val]:
        k['field']=src.uniform(0.,.26,(97,3,len(lamps)))
    run=dict(meter.SOLVE,retained=3)
    a=meter.choose_rig(train,val,lamps,run)
    val['target']*=.23
    b=meter.choose_rig(train,val,lamps,run)
    assert a['choice']==b['choice'] and a['fit']==b['fit'] and a['test']!=b['test']
    assert len(a['trials'])==3


def test_eye_panel_brightness_and_key_side_are_photographic_constraints():
    lamps=[lamp for group in meter.arrange(panels()).values() for lamp in group]
    data=toy()
    data['field']=np.ones((97,3,len(lamps)))*.117
    design=dict(meter.SOLVE['views'][0],panel=1,key_side=1,panel_watt=[.45,.54])
    opt=meter.constraint(design,lamps,meter.SOLVE)
    for trial in meter.shortlist(data,lamps,4,opt):
        assert lamps[trial['ids'][0]]['xyz'][0]>0.
        assert trial['ids'][-1]==[n for n,q in enumerate(lamps) if q['role']=='Eye'][1]
    sol=meter.tune(toy(),np.ones((5,3)),opt)
    assert .44999<=sol['factor'][-1].max()*meter.OPT['panel_power']<=.54001
    assert 'selected_eye' not in meter.SOLVE
    few=[q for q in lamps if q['role']!='Eye']+[lamps[-1]]
    assert meter.constraint(design,few,meter.SOLVE)['selected_eye']==len(few)-1


def test_measured_profile_verifies_trial_winner_and_colour_settings():
    opt=copy.deepcopy(meter.SOLVE)
    style=opt['views'][0]
    lamps=[lamp for group in meter.arrange(panels()).values() for lamp in group]
    cal=meter.constraint(style,lamps,opt)
    ids=[0,7,13,16,cal['selected_eye']]
    gain=np.ones((5,3))
    gain[4]=np.mean(cal['bounds'][4])
    doc=dict(anchor=dict(name='soft',lens=66.,distance=.538),lamps=lamps,settings=meter.OPT)
    answer=dict(choice=ids,winner=0,gain=gain.tolist(),fit=.05,test=.064,
        trials=[dict(loss=cost,ids=ids,factor=gain.tolist()) for cost in [.006,.009]])
    ready=meter.recreate(0,doc,style,answer,opt)
    assert ready['name']=='metered_01'
    assert ready['lens']==style['lens']
    assert ready['eyelight']['location']==lamps[ids[-1]]['xyz']
    for bad in [dict(answer,winner=1),dict(answer,choice=ids[:-1]+[0]),dict(answer,fit=float('nan')),
                dict(answer,gain=(gain*1.15).tolist())]:
        with pytest.raises(ValueError):
            meter.recreate(0,doc,style,bad,opt)


def test_unobservable_glass_does_not_prevent_conventional_portraits(tmp_path):
    assert meter.profiles(tmp_path/'unused',tmp_path,[],[],False)==[]
