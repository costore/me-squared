import numpy as np
import pytest
from scripts.camera import Camera
from scripts import portrait_depth as p


def test_shape_bumps_leave_contacts_rest_garment_and_orbit_fixed():
    v=np.array([[.1,4.,127.],[35.,-13.,99.],[.0,-56.,111.],[-41.,12.,96.],
        [32.,34.,99.],[10.,22.,106.],[0.,-27.,112.],[-3.,-22.,115.],[.1,3.,-70.],
        [30.,-100.,82.],[50.,-43.,-31.],[0.,135.,47.],[0.,30.,74.]])
    field=p.field(v)
    assert field.shape==(len(v),len(p.OPT['modes']))
    assert np.allclose(field[4:],0.)
    assert np.all(np.max(field[:4],1)>.46)
    assert np.min(field)>=0. and np.max(field)<=1.
    left=field[3]
    assert np.max(np.abs(left-p.field(v[3:4]*[-1,1,1])))>.38


def test_walsh_probe_set_balanced_resolvable_without_moving_lens():
    v=np.array([[0.,2.,127.],[40.,-11.,98.],[.0,-60.,111.],[-37.,4.,96.],
                [9.,23.,109.],[-27.,35.,92.]])
    camera=Camera(1280,1707,[.07,-.01,-.03,1.,-5.,430.,1859.])
    b=p.field(v)
    design=p.controls(np.max(b,axis=0).shape[0],p.OPT)
    assert len(design)>b.shape[1]+1
    # Each input mode can be recovered independently of the others and the mean.
    assert np.linalg.matrix_rank(np.c_[np.ones(len(design)),design])==b.shape[1]+1
    assert np.max(abs(np.mean(design,axis=0)))<1.e-7
    moves=p.probes(v,camera,b,design,p.OPT)
    assert moves.shape==(len(design),len(v),3)
    assert np.max(abs(moves[:,-2:]))==0.
    assert np.max(abs(moves))<=p.OPT['safety_mm']+.0001
    for move in moves:
        assert np.max(abs(camera.project(v+move)-camera.project(v)))<.0001
    assert np.allclose(camera.depth(v+moves[1])-camera.depth(v),b@design[1],atol=.0001)


def test_align_scale_and_shift_robust_to_a_bad_strip_preserves_features():
    rng=np.random.default_rng(8448)
    raw=np.linspace(.18,.275,3500)
    goal=305.+(raw-.18)*335.+.027*rng.standard_normal(len(raw))
    weight=np.ones(len(raw))
    goal[:154]+=19.
    goal[-94:]-=6.
    weight[-94:]=0.
    fit=p.align(raw,goal,weight,scale_range=(20.,3000.))
    assert fit['slope']==pytest.approx(335.,abs=.63)
    assert fit['offset']==pytest.approx(244.7,abs=.26)
    assert fit['trimmed_mae']<.067
    with pytest.raises(ValueError):
        p.align(np.ones_like(raw),goal,weight)
    with pytest.raises(ValueError):
        p.align(-raw,goal,weight)


def test_response_estimator_rejects_sign_inversion_and_ignores_exposure_offset():
    rng=np.random.default_rng(84911)
    code=p.controls(4,p.OPT)
    n=2736
    weights=rng.uniform(.3,1.,n)
    response=rng.normal(size=(n,4))
    response[:,1]+=np.linspace(0.,.2,n)
    jac=response*np.array([.81,-1.,1.17,.0])
    x=code@jac.T+rng.normal(size=n)[None]+rng.normal(size=(len(code),n))*.027
    fit=p.response(x,code,response,weights)
    assert np.allclose(fit['gain'],[.81,-1.,1.17,0.],atol=.007)
    assert np.max(np.abs(fit['measured']-jac))<.18
    assert fit['usable'].tolist()==[True,False,True,False]
    assert np.all(fit['agreement'][[0,2]]>.96)


def test_validation_displacements_are_unused_in_response_fit():
    v=np.array([[0.,3.,127.],[14.,3.,115.],[38.,6.,99.],[0.,-58.,110.]])
    cam=Camera(900,1080,[0,0,0,0,0,460.,1240.])
    b=p.field(v)
    design=p.controls(b.shape[1])
    all_moves,schedule=p.calibration(v,cam,b,p.OPT)
    assert schedule['training']==list(range(len(design)))
    assert schedule['neutral']==len(design)
    assert len(schedule['test'])>=2
    assert set(schedule['training']).isdisjoint(set(schedule['test']))
    assert np.max(abs(all_moves[schedule['neutral']]))==0.
    assert np.allclose(all_moves[schedule['test'][0]],-all_moves[schedule['test'][1]])
    for index in schedule['test']:
        assert not np.allclose(all_moves[index],0.)
        assert not any(np.allclose(all_moves[index],probe) for probe in all_moves[:len(design)])


def test_shape_study_resumes_only_with_verified_files(tmp_path):
    from scripts.common import digest,write
    shots=tmp_path/'measurements'
    shots.mkdir()
    inp=shots/'plan.json'
    write(inp,dict(data='final'))
    filename=shots/'00.png'
    assert not p.complete(shots,1)
    filename.write_bytes(b'known')
    write(shots/'verification.json',dict(plan=digest(inp),restored=True,images=[digest(filename)]))
    assert p.complete(shots,1)
    assert not p.complete(shots,2)
    filename.write_bytes(b'different')
    assert not p.complete(shots,1)


def test_aligned_differences_remove_global_depth_gauge_on_fixed_points():
    raw=np.linspace(.16,.29,2048)
    actual=387.*raw+238.
    weight=np.ones(len(raw))
    reference=weight.copy()
    reference[654:801]=0
    measured=(3.9*raw+.05).copy()
    measured[697:740]+=.02
    gauges,fields=p.depths({'photo':measured,'matched':raw},actual,weight,reference)
    assert np.max(abs(fields['photo'][:695]-fields['matched'][:695]))<1.e-5
    assert np.mean(fields['photo'][700:739]-actual[700:739])==pytest.approx(.02*387./3.9)
    assert gauges['matched']['correlation']>.9999


def test_reject_flip_inconsistent_correction_and_identify_confident_modes():
    raw=np.array([[1.1,.71,1.1,.3],[1.2,.55,-.96,.37],[1.1,.67,-1,.39],[1.21,.68,-1.02,.35]])
    agree=np.ones_like(raw,dtype=bool)
    agree[:3,3]=False
    dist=p.consensus(raw,agree,max_step=.92)
    assert np.all(abs(dist['change'])<=.92)
    assert .68<dist['change'][0]<=.92
    assert .27<dist['change'][1]<.70
    assert dist['change'][3]==0. and dist['count'][3]==1
    assert dist['consistency'][2]<dist['consistency'][0]


def test_hidden_layer_qualification_requires_independent_signed_prediction():
    rng=np.random.default_rng(84)
    field=rng.normal(size=(173,4))
    weight=rng.uniform(.2,1.,173)
    positive=field@np.array([.9,.6,-.1,-.4])
    measured=positive*.97+rng.normal(size=173)*.03
    assert p.predictive_error(positive,measured,weight)<.09
    assert p.predictive_error(positive,-measured,weight)>1.8
    with pytest.raises(ValueError):
        p.predictive_error(positive,measured,np.zeros(173))


def test_separate_depth_checkpoint_has_opposite_sign_and_different_units():
    raw=np.linspace(.428,.439,2048)
    z=310.+(.439-raw)*16311.
    weight=np.ones(len(raw))
    observed=raw.copy()
    observed[20:80]-=.0004
    fixed=weight.copy()
    fixed[:100]=0.
    gauges,rows=p.depths({'photo':observed,'matched':raw},z,weight,fixed)
    assert gauges['matched']['native_slope']==pytest.approx(-16311.)
    assert gauges['matched']['orientation']==-1
    assert np.allclose(rows['matched'],z)
    assert np.mean(rows['photo'][20:80]-z[20:80])==pytest.approx(6.5244)
    with pytest.raises(ValueError):
        p.depths({'photo':-observed,'matched':raw},z,weight,fixed)


def test_pointwise_reconstruction_handles_missing_columns_and_scattered_shadows():
    rng=np.random.default_rng(91)
    mesh=rng.normal(size=(1457,4))
    coef=np.array([.59,.237,-.22,.0])
    y=mesh@coef
    mask=np.ones(len(y))
    y[32:121]+=32.
    y[191:330]+=19.
    mask[191:330]=0.
    valid=np.array([True,True,True,False])
    fit=p.solve(mesh,y,mask,valid,.0,.27)
    assert np.allclose(fit,coef,atol=.017)
    assert not np.any(p.solve(mesh,y,mask,np.zeros(4,bool),.02,.27))
    assert fit[3]==0.


def test_response_qualification_on_independent_opposite_displacements():
    code=p.controls(4)
    rng=np.random.default_rng(837)
    design=rng.normal(size=(2344,4))
    observed=design*np.array([.63,.69,.18,-.77])
    validation=np.array([.67,.89,-.92,1.02])
    y=code@observed.T+.002*rng.standard_normal((len(code),len(design)))
    check=observed@validation
    weights=np.ones(len(design))
    calib=p.test_response(y,code,design,weights,check,validation)
    assert calib['independent_error']<.02
    assert calib['usable'].tolist()==[True,True,True,False]
    wrong=p.test_response(y,code,design,weights,-check,validation)
    assert not np.any(wrong['usable'])


def test_comparison_scores_only_unseen_pixels_with_a_fixed_prior():
    controls=np.linspace(-1.,1.,121)
    w=np.ones(len(controls))
    original=controls*2.
    proposed=original*.87
    held=np.arange(len(controls))%4==0
    scores=p.measure(original,proposed,w,held,2.)
    assert .81<scores['ratio']<.95
    proposed[~held]=100.
    assert p.measure(original,proposed,w,held,2.)==scores


def test_prediction_keys_and_sensitivity_use_simulated_geometry_not_holdout_targets():
    rng=np.random.default_rng(81)
    n=1778
    z=np.linspace(314.,351.,n)
    w=np.ones(n)
    ref=w.copy()
    ref[310:720]=0.
    held=np.arange(n)%4==3
    basis=np.zeros((n,2))
    basis[350:469,0]=1.
    basis[554:702,1]=1.
    geo=dict(z=z,held=held,reference=ref,weight=w,confidence=w,basis=basis,ids=np.arange(n))
    code=p.controls(2)
    a=np.array([.61,-.92])
    series=dict(training=list(range(len(code))),neutral=len(code),test=[len(code)+1,len(code)+2],
                coefficients=np.vstack([code,np.zeros(2),a,-a]))
    responses={}
    def observation(x):
        return dict(depth=(x-246.)/342.,inside=np.ones(n,bool))
    for i,s in enumerate(series['coefficients']):
        key='d%02d'%i if i!=series['neutral'] else 'matched'
        responses[key]=observation(z+basis@(s*.51)+rng.normal(size=n)*.0001)
    expected={'photo':observation(z+basis@np.array([.32,-.28])),'matched':observation(z)}
    measure=p.channel('depth',geo,responses)
    fitted=p.calibrate(measure,basis,series,geo,p.OPT)
    assert np.allclose(fitted['gain'],.51,atol=.004)
    assert fitted['usable'].all()
    obs=p.channel('depth',geo,expected)
    before=p.estimate(fitted,basis,obs,geo,'depth',p.OPT)
    assert .31<before[0]<.73 and -.69<before[1]<-.27
    expected['photo']['depth'][held]=.93
    after=p.estimate(fitted,basis,p.channel('depth',geo,expected),geo,'depth',p.OPT)
    assert np.allclose(before,after,atol=.0001)


def test_deform_is_bound_by_angular_strain_never_moves_a_protected_region():
    v=np.array([[-10,-10,110],[10,-10,110],[10,10,110],[-10,10,110]],float)
    q=np.array([[0,1,2,3]],np.int32)
    cam=Camera(1280,1707,[.07,-.01,-.03,1.,-5.,430.,1859.])
    basis=np.array([[0,0],[.8,1.],[.85,.84],[0,0]])
    geo=dict(v=v,q=q,cam=cam,basis=basis)
    after,info=p.limit(geo,np.array([1.4,1.4]),dict(p.OPT,max_motion_mm=.95,max_angle=5.))
    assert np.max(abs(cam.project(v)-cam.project(after)))<.0001
    assert np.allclose(v[[0,3]],after[[0,3]])
    assert np.max(abs(after-v))<.96
    assert 0.<info['fraction']<.9
    assert info['projection_change_px']<.0001
    assert info['max_angle_deg']<=5.


def test_rejects_unqualified_consistent_votes_and_ignores_validation_crops():
    shifts=[[.6,.2,.8],[.61,.2,.81],[.62,.24,.94],[.64,.19,.98]]
    rows=[dict(sensor='normal',level=0,change=x,usable=[True,True,True]) for x in shifts]
    rows+= [dict(sensor='depth',level=1,change=[.81,-.9,.39],usable=[True,True,False]) for _ in range(4)]
    rows+= [dict(sensor='normal',level=2,change=[-1.,1.,1.],usable=[True,True,True]) for _ in range(8)]
    result=p.combine(rows,p.OPT)
    assert .36<result['change'][0]<.9
    assert result['change'][1]==0.
    assert result['change'][2]==0.
    assert len(result['usable'])==3


def test_validation_uses_crops_reserved_from_the_fit():
    rng=np.random.default_rng(7821)
    n=3200
    z=np.linspace(304.,348.,n)
    reference=np.ones(n)
    ref=reference.copy()
    ref[660:1550]=0.
    w=np.ones(n)
    h=np.arange(n)%4==2
    observation=np.sin(np.linspace(0.,15.,n))
    observation[ref>.5]=0
    key=('depth',p.OPT['held_level'],False)
    unused=('depth',0,True)
    geo=dict(weight=w,reference=ref,z=z,held=h,confidence=w)
    def record(delta):
        return dict(depth=(z-212.+delta*observation)/370.,inside=np.ones(n,bool))
    initial={key:dict(photo=record(1.),matched=record(0.)),unused:dict(photo=record(10.),matched=record(0.))}
    newer={key:dict(matched=record(.25)),unused:dict(matched=record(-1.))}
    records=p.validation(geo,initial,newer,np.ones(n),p.OPT)
    assert len(records)==1
    assert records[0]['sensor']=='depth'
    assert records[0]['local']['ratio']==pytest.approx(.75,abs=.005)
    newer[key]['matched']['depth'][~h]+=0.
    assert p.validation(geo,initial,newer,np.ones(n),p.OPT)[0]['local']==records[0]['local']


def test_validation_rejects_no_joint_gain_or_cross_model_disagreement():
    def votes(a,b,c,d):
        return [dict(sensor=k,model=m,local=dict(ratio=r),global_skin=dict(ratio=r*.4+.6))
                for k,m,r in [('normal','normal',a),('normal','multi-task',b),
                              ('depth','depth',c),('depth','multi-task',d)]]
    assert p.verdict(votes(.917,.921,1.02,.936))[0]
    assert not p.verdict(votes(.76,.71,1.18,1.17))[0]
    assert not p.verdict(votes(1.001,.997,1.,1.))[0]
    assert not p.verdict(votes(.91,.94,1.16,.94))[0]


def test_inference_environment_and_photo_geometry_study_part_of_pipeline_signature():
    from scripts.pipeline import plan
    from scripts.common import read,ROOT
    steps={stage.label:stage for stage in plan()}
    assert list(steps).index('annulus')<list(steps).index('depth_response')<list(steps).index('studio')
    names={path.name for path in steps['depth_response'].files}
    assert {'portrait-depth.json','david.json','portrait_depth.py','david_infer.py','david.py',
            'probe_head.py','registered_variant.py','transfer_relief.py','requirements-david.lock'}<=names
    assert '33_portrait_depth' in {file.name for file in steps['depth_response'].managed()}
    assert read(ROOT/'configs/delivery.json')['selector'] in steps
