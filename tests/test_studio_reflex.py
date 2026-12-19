from pathlib import Path
import numpy as np
import pytest

from scripts import studio_reflex as s


def test_plane_accepts_forward_paths_only_and_handles_grazing_rays():
    # Receiver y is negative in the studio world.
    p=np.array([[0.,-.1,.03],[.1,-.2,.06],[.03,.2,0.],[0.,-.25,.1]])
    d=np.array([[.1,-1.,.06],[.1,1.,0.],[.1,0.,.4],[0.,-.8,-.13]])
    xy=s.plane(p,d,-.7)
    assert np.isfinite(xy[[0,3]]).all()
    assert not np.isfinite(xy[[1,2]]).any()
    assert np.allclose(xy[[0,3]],[[.06,.066],[0.,.026875]])


def test_bilateral_search_avoids_spectacle_glare_and_aims_at_both_eyes():
    rng=np.random.default_rng(367)
    rays=[]
    for scene in (0,1):
        for k in (0,1):
            def emit(n,axis,where,interface):
                xy=rng.normal(axis,.025,size=(n,2))
                pos=np.tile([0.,-.1,.03],(n,1))
                u,v=rng.normal(where,.009,size=(n,2)).T
                ray=np.column_stack([u,np.full_like(u,-.6),v-.03])
                return np.column_stack([np.tile([scene,k,interface],(n,1)),xy,pos,ray])
            rays.append(emit(2450,[-.1,.18],[.6,-.26],2))
            rays.append(emit(45,[-.25,.04],[.24,.152],2))
            rays.append(emit(45,[.25,.04],[-.24,.152],2))
            rays.append(emit(156,[.25,.04],[-.24,.152],0))
            if k==0:
                rays.append(emit(45,[.28,.02],[.38,.18],2))
    matrix=np.concatenate(rays)
    opt=dict(s.OPT,depth_m=-.7,spacing_m=.006,views=['front','matched'],
             weights=[1.,1.],panels_mm=[[84.,92.]])
    best=s.candidates(matrix,opt)[0]
    assert np.allclose(best['location'],[.24,-.7,.152],atol=.055)
    assert all(r['target']>0. and r['glare']==0. for r in best['paths'])
    assert len(best['paths'])==4
    assert np.allclose(best['size'],[.084,.092])


def test_search_rejects_unobserved_or_unphysical_paths():
    with pytest.raises(ValueError):
        s.candidates(np.zeros((0,11)))
    with pytest.raises(ValueError):
        s.plane(np.ones((2,3)),np.full((2,3),np.inf),-.7)


def test_metrics_penalize_oversized_or_missing_glints_and_blocked_shadows():
    r=dict(median=.089,active=.034,cluster=.012,peak=.55,near_black=.06)
    target=s.visibility_cost(r)
    for change in [dict(median=.019,near_black=.43),dict(active=.002,peak=.089),
                   dict(active=.32,cluster=.144),dict(median=.367)]:
        assert s.visibility_cost(dict(r,**change))>target+.008


def test_light_trials_are_deterministic_and_do_not_mutate_existing_fill():
    import copy
    from scripts.common import ROOT,read
    options=read(ROOT/'configs/studio-search.json')['options']
    other=copy.deepcopy(options)
    panels=[dict(location=[x,-.76,.13],size=[.09,.103]) for x in [-.33,.29,.465,-.092]]
    trials=s.trials(options,panels)
    names=[q['name'] for q in trials]
    assert options==other and len(names)>=3 and len(names)==len(set(names))
    assert not set(names)&{p['name'] for p in options}
    assert all(q['eyelight']['power']>0 and q['lights']['Softbox'][2]>0 for q in trials)
    assert len({q['eyelight']['location'][0] for q in trials})>=2
    assert s.trials(options,[])==[]
    assert s.trials(options,panels)==trials


def test_aperture_includes_final_stroma_rotation_and_pupil_sign():
    from scripts.glare import iris_frame
    base=dict(axis=[0.,0.,1.],side='R')
    y=np.deg2rad(-4.)
    opts=dict(axis_shift_rad={'R':[y,.06]},
        detailed=dict(stroma=dict(active=dict(pitch_deg=[2.78,1.76]))))
    q=iris_frame(base,opts)
    pitch=.06+np.deg2rad(2.78)
    assert np.allclose(q[:,2],[np.sin(y)*np.cos(pitch),np.sin(pitch),np.cos(y)*np.cos(pitch)])
    assert np.allclose(iris_frame({**base,'side':'L'},opts)[1,2],np.sin(np.deg2rad(1.76)))


def test_publication_uses_its_own_optical_data_and_detects_a_stale_solution(tmp_path):
    from scripts.common import read,write,digest,ROOT
    from scripts.delivery import studio_profiles
    config=dict(options=read(ROOT/'configs/studio-search.json')['options'],reverse_trace=True)
    src=tmp_path/'look.blend'
    src.write_bytes(b'unrelated-test')
    with pytest.raises((ValueError,FileNotFoundError)):
        studio_profiles(src,tmp_path,config)
    base=tmp_path/'rays'
    base.mkdir()
    source=base/'paths.npy'
    np.save(source,np.eye(11))
    selected=next(p for p in config['options'] if p['name']==s.OPT['anchor'])
    write(base/'paths.json',dict(scene=digest(src),profile=selected,options=s.OPT))
    write(base/'directions.json',dict(params=digest(base/'paths.json'),hash=digest(source)))
    write(base/'positions.json',dict(source=digest(source),candidates=[]))
    with pytest.raises(ValueError):
        studio_profiles(src,tmp_path,config)
    assert studio_profiles(src,tmp_path,{'options':[{'name':'classic'}]})=={'options':[{'name':'classic'}]}


def test_outer_spectacle_scan_measures_areas_outside_the_iris_field():
    u,v=s.window(65,False)
    x,y=s.window(65,True)
    assert max(abs(u))<2. and max(abs(v))<1.2
    assert x[0]<-5. and y[0]<-4.6 and x[-1]>5. and y[-1]>4.6
    assert np.min(abs(x))<1.e-7 and np.min(abs(y))<1.e-7
    assert np.isclose(np.diff(x).mean(),np.diff(u).mean(),rtol=.03)
    assert np.isclose(np.diff(y).mean(),np.diff(v).mean(),rtol=.03)


def test_clear_corneal_highlight_can_still_reflect_off_the_outer_lens():
    def beam(kind,u,v,location,count):
        return np.tile([0.,0.,float(kind),u,v,0.,-.1,.04,location,-.6,.06],(count,1))
    samples=np.vstack([beam(2,.2,.1,-.26,30),beam(2,.2,.1,.26,30),
                       beam(2,.12,.0,1.12,1980),beam(0,-3.7,1.26,-.26,661)])
    opt=dict(s.OPT,depth_m=-.7,views=['front'],weights=[1.],panels_mm=[[90.,77.]])
    q=s.candidates(samples,opt)
    assert np.isclose(q[0]['location'][0],.26,atol=.055)
    assert q[0]['paths'][0]['glare']==0.


def test_panel_screen_unlit_eye_is_not_offset_by_the_other_eye():
    support={'view':'front','eye':0}
    assert s.blocked(support,np.asarray([.0004,.008,.008]),np.asarray([.03,.181,.024]),
                     dict(s.OPT,minimum_return=.002,outer_flare=.14)).tolist()==[True,True,False]
    assert not s.blocked(dict(support,view='left45'),np.asarray([.0]),np.asarray([.276]),
                     dict(s.OPT,minimum_return=.002,outer_flare=.14))[0]
