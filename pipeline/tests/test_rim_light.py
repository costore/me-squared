import numpy as np
import pytest
from scripts import rim_light as model


def test_axis_to_measured_position_is_inverse_of_original_sphere():
    opt=dict(model.OPT,distance_m=.82,origin=[0.,-.072,.021])
    light=model.incident(-47.,63.,opt)
    assert np.allclose(light['position'],[-.27226265864,-.32588903657,.75162534983])
    assert np.linalg.norm(np.subtract(light['position'],opt['origin']))==pytest.approx(.82)
    samples=model.dome(opt)
    assert len(samples)>1000 and min(x['elevation'] for x in samples)>0.


def test_ray_score_tracks_dark_band_and_ignores_frame_specular_pixels():
    t=np.linspace(-1,1,35)
    focus=t[None,:]-.153*np.sin(np.arange(22)[:,None]*.1)
    shadow=np.exp(-((focus/.25)**2))*.51
    target=np.exp(-shadow)*.63
    baseline=np.full_like(target,.63)
    target[:,1]=.06
    valid=np.ones_like(target,bool)
    valid[:,1]=False
    occ=np.stack([abs(focus+.5)<.16,abs(focus)<.16,abs(focus-.5)<.16])
    pixel=np.ones_like(occ,'f')*.84
    score=model.preference(occ,pixel,valid,target,baseline,np.ones_like(target),1.92)
    assert score.argmax()==1 and score[1]>.78
    pixel[1]=0.
    assert model.preference(occ,pixel,valid,target,baseline,np.ones_like(target),1.92)[1]<=.0


def test_direction_selection_preserves_real_position_when_aiming():
    sample=model.incident(34.,70.,model.OPT)
    other=model.incident(33.96,69.90,model.OPT)
    distant=model.incident(-37.,70.,model.OPT)
    ids=model.select([sample,other,distant],[.8,.73,.69],2,2.)
    assert ids==[0,2]
    surface=np.array([.036,-.095,.01])
    lamp=model.beam(sample,surface,.015,14.)
    assert np.allclose(lamp['position'],sample['position'])
    assert np.allclose(lamp['target'],surface)
    assert lamp['spread']==pytest.approx(np.deg2rad(14.))
    assert lamp['energy']>0.


def test_labial_responses_appear_in_journal_once():
    from scripts.pipeline import plan
    rows=plan()
    names=[r.label for r in rows]
    assert len(set(names))==len(names)
    assert names.index('whisker_response')<names.index('labial')<names.index('studio')
    node=rows[names.index('labial')]
    assert {'labial.json','labial.py','probe_labial.py'}<={p.name for p in node.files}
    assert '30_labial' in {p.name for p in node.managed()}


def test_every_emitter_is_measured_and_position_invariant_to_spread():
    def data(a,b):
        return dict(incident=model.incident(a,b),train=.7,hold=.67)
    rows=[dict(receiver=[.03,-.1,.002],retained=[data(-44,65),data(24,74)]),
          dict(receiver=[-.03,-.1,.001],retained=[data(20,48),data(24,47)])]
    candidates=model.emitters(rows,model.OPT)
    assert len(candidates)>=6
    for e in candidates:
        assert e['energy']>0. and .009<e['diameter']<.11
        dz=[0.]+[x[2] for x in model.OPT['narrow']
                  if x[0]==e['diameter'] and np.isclose(np.deg2rad(x[1]),e['spread'])]
        assert any(e['position']==v['incident']['position'] and
                   np.allclose(e['target'],np.asarray(d['receiver'])+[0.,0.,z])
                   for d in rows for v in d['retained'] for z in dz)
    assert len({e['spread'] for e in candidates})>=2


def test_receiver_lines_follow_the_same_holdout_as_the_exposure_solver():
    from scripts.practicals import sections
    marks=[dict(polyline=[[18.,2.],[20.,23.],[96.,42.]],width=12.,strength=.51,feather=3.),
           dict(polyline=[[15.,2.],[55.,39.],[88.,45.]],width=17.,strength=.38,feather=2.),
           dict(polyline=[[22.,6.],[40.,24.],[106.,76.]],width=16.,strength=.32,feather=1.)]
    xy,*_=sections(marks,1.)
    start=sum(len(sections([m],1.)[0]) for m in marks[:2])
    held=(np.arange(len(xy))//4)%6==1
    assert np.array_equal(model.withheld(marks,2),held[start:])
    assert np.array_equal(model.withheld(marks,0),held[:len(sections(marks[:1],1.)[0])])


def test_unmix_each_incoming_light_to_protect_the_bright_skin():
    lamps=[dict(position=None),model.incident(-44.,65.),model.incident(-44.1,65.3)]
    assert model.separate(lamps)==[[0],[1],[2]]


def test_rim_search_persists_all_photometry_and_geometry():
    from scripts.pipeline import plan
    from scripts.common import ROOT,read
    steps={step.label:step for step in plan()}
    assert list(steps).index('labial')<list(steps).index('rim_key')<list(steps).index('studio')
    assert {'probe_shadow.py','probe_spot.py','rim-light.json','rim_light.py'}<=set(
            path.name for path in steps['rim_key'].files)
    assert '31_rim_incidence' in {path.name for path in steps['rim_key'].managed()}
    assert read(ROOT/'configs/delivery.json')['selector'] in steps


def test_cutoff_lobe_offsets_keep_lamp_origin_and_measured_axis():
    surface=[.03,-.1,.004]
    hit=model.incident(24.,74.)
    source=[dict(receiver=surface,retained=[dict(incident=hit)])]
    opts={**model.OPT,'narrow':[[.012,3.15,-.008],[.023,4.75,.006]]}
    batch=model.emitters(source,opts)
    focused=[b for b in batch if b['spread']<np.deg2rad(5.)]
    assert len(focused)==2
    assert all(b['position']==hit['position'] for b in focused)
    assert np.allclose([b['target'][2] for b in focused],[-.004,.010])
    assert surface==[.03,-.1,.004]


def test_small_aperture_sampling_independent_of_tree_for_fitted_rig_only():
    config=dict(light={},camera={},optical_scene={})
    choice=dict(selected=dict(gamma=1.0),lamps=[dict(position=None),dict(position=[1.,1.,0.],spread=.031)])
    model.apply(config,choice)
    detail=config['optical_scene']['detailed']
    assert detail['angular']==[dict(index=1,value=.031)]
    assert detail['use_light_tree'] is False
    assert config['quality']>=160
