from pathlib import Path
import pytest


def test_stage_journal_detects_changed_settings_and_missing_or_mutated_outputs(tmp_path):
    from scripts.journal import Journal,signature
    base=tmp_path/'work'
    out=base/'checkpoints'
    out.mkdir(parents=True)
    cfg=tmp_path/'settings'
    cfg.write_text('original')
    store=Journal(base)
    record=out/'proof'
    sign=signature('prior',{'samples':18},[cfg])
    assert not store.valid('fit',sign)
    store.start('fit',sign)
    record.write_bytes(b'real artifact')
    store.finish('fit',[record],dict(views=1))
    journal=Journal(base)
    assert journal.valid('fit',sign)
    assert not journal.valid('fit',signature('prior',{'samples':19},[cfg]))
    cfg.write_text('revised')
    assert sign!=signature('prior',{'samples':18},[cfg])
    record.write_bytes(b'fake artifact')
    assert not journal.valid('fit',sign)
    record.unlink()
    assert not journal.valid('fit',sign)


def test_pending_or_failed_validation_or_zero_bytes_never_counts(tmp_path):
    from scripts.journal import Journal
    store=Journal(tmp_path)
    store.start('skin','hash')
    path=tmp_path/'skin.blend'
    path.touch()
    with pytest.raises(ValueError):
        store.finish('skin',[path],{})
    assert store.resumable('skin','hash') and not store.resumable('skin','other')
    assert not store.valid('skin','hash')


def test_archive_preserves_products_and_excludes_source_assets(tmp_path):
    from scripts.journal import Journal
    inputs=tmp_path/'assets'
    inputs.mkdir()
    (inputs/'photo.jpg').write_text('untouched')
    out=tmp_path/'outputs'
    out.mkdir()
    p=out/'portrait.blend'
    p.write_text('old')
    store=Journal(tmp_path)
    with pytest.raises(ValueError):
        store.archive([inputs,out])
    assert (inputs/'photo.jpg').read_text()=='untouched'
    store.archive([p])
    assert not p.exists()
    assert (store.backup/'outputs'/'portrait.blend').read_text()=='old'
    assert inputs.exists()


def test_isolated_run_shares_models_never_images(tmp_path):
    import subprocess,os,sys,json
    from scripts.common import ROOT
    program="""from scripts.common import CP,OUT,REPORT,TEX,MODELS
import json
print(json.dumps(list(map(str,[CP,OUT,REPORT,TEX,MODELS]))))"""
    result=subprocess.check_output([sys.executable,'-c',program],
           env=dict(os.environ,PORTRAIT_RUN_DIR=str(tmp_path)))
    assert list(map(Path,json.loads(result)))==[tmp_path/x for x in
        ('checkpoints','outputs','reports','textures')]+[ROOT/'models']


def test_stage_cache_restarts_at_fault_and_keeps_originals(tmp_path):
    from scripts.pipeline import Stage,run
    calls=[]
    def fake(label):
        path=tmp_path/'reports'/label
        def compute():
            calls.append(label)
            path.parent.mkdir(exist_ok=True)
            path.write_text('v'+str(len(calls)))
        return Stage(label,compute,lambda:([path],{'passed':True}),lambda:[path],
                     files=[],settings={})
    plan=[fake(k) for k in ['photos','fit','shade']]
    run(plan,tmp_path,to='fit')
    assert calls==['photos','fit']
    run(plan,tmp_path)
    assert calls==['photos','fit','shade']
    (tmp_path/'reports/fit').write_text('work in progress')
    run(plan,tmp_path)
    assert calls==['photos','fit','shade','fit','shade']
    assert next((tmp_path/'history').glob('*/reports/fit')).read_text()=='work in progress'
    run(plan,tmp_path,restart='shade')
    assert calls[-2:]==['shade','shade']
    with pytest.raises(ValueError):
        run(plan,tmp_path,to='fit',restart='shade')


def test_feedback_stage_owns_only_its_own_versions(tmp_path):
    from scripts.pipeline import versions
    for key in ['p01_contact','p13_balance','p14_normals','photo_01','clear_01','round_04',
                'intrinsic_01','p140_disabled','user_photo','user_copy']:
        (tmp_path/key).mkdir()
    assert sorted(f.name for f in versions(tmp_path,1,13,['photo','clear']))==[
                 'clear_01','p01_contact','p13_balance','photo_01']
    assert [f.name for f in versions(tmp_path,14,17,['intrinsic']) if f.name.startswith('p')]==['p14_normals']
    assert [f.name for f in versions(tmp_path,0,0,['round'])]==['round_04']


def test_neural_and_physical_branches_are_gated_in_the_one_click_path():
    from scripts.pipeline import feedback_stages
    labels=[s.label for s in feedback_stages()]
    assert labels[:8]==['feedback','depth','polish','illumination','normals','restore','finish','fidelity']
    for s in feedback_stages():
        assert all(p.is_file() for p in s.files),s.label


def test_disabled_illumination_has_no_invalid_dependency_on_a_diffuse_search(tmp_path):
    from scripts.pipeline import use_search
    label=tmp_path/'11_illumination/calibration.json'
    label.parent.mkdir()
    label.write_text('{"compatible":false}')
    assert use_search(tmp_path,'clear')
    assert not use_search(tmp_path,'diffuse')
    label.write_text('{"compatible":true}')
    assert use_search(tmp_path,'diffuse')


def test_aperture_stage_hashes_include_physical_environment_and_new_groom_inputs():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert 'aperture' in steps
    inputs={p.name for p in steps['aperture'].files}
    assert {'room.json','probe_glints.py','incident.json','lash_fit.py','arch.py','bevel.py'}<=inputs
    assert list(steps).index('aperture')>list(steps).index('character')


def test_cartilage_and_masked_hair_have_full_versioned_dependencies():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    labels=list(steps)
    assert labels.index('aperture')<labels.index('materials')<labels.index('structure')
    inputs={f.name for f in steps['structure'].files}
    assert {'whisker.json','gauge.json','anchor.json','nasal.json','cartilage.json',
            'anchor.py','cartilage.py','finishing.py','hidden_groom.py'}<=inputs
    assert all(p.is_file() for p in steps['structure'].files)
    assert 'appearance-weights.json' in [p.name for p in steps['materials'].files]


def test_ocular_stage_starts_from_contact_checked_strands_and_lamps():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    order=list(steps)
    assert order.index('structure')<order.index('ocular')
    assert {'probe_slats.py','slats.json','conjunctiva.json','lid_fan.json'}<={
                    p.name for p in steps['ocular'].files}


def test_measured_skin_and_optical_response_have_separate_checkpoints():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('ocular')<list(steps).index('tissue')<list(steps).index('capture')
    for key,wanted in [('tissue',{'probe_response.py','response.json','epidermis.py','probe_grain.py',
                                'microrelief.json','microrelief.py','surface_response.py'}),
                       ('capture',{'sensor.json','practicals.json','sensor.py','practicals.py',
                                 'probe_sensor.py','probe_penumbra.py'})]:
        assert wanted<={p.name for p in steps[key].files}
        assert all(p.is_file() for p in steps[key].files)


def test_orbital_and_complexion_dependencies():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('capture')<list(steps).index('refinement')
    assert {'orbital.json','appearance-metrics.json','complexion.json','patch_network.py',
            'orbital.py','complexion.py','appearance_metrics.py'}<={p.name for p in steps['refinement'].files}
    assert all(p.is_file() for p in steps['refinement'].files)


def test_individual_pigmentation_is_a_linked_stage():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('refinement')<list(steps).index('follicles')
    assert {'follicles.py','filament_fit.py','filament.py','filament.json'}<={
                    p.name for p in steps['follicles'].files}
    assert all(p.is_file() for p in steps['follicles'].files)


def test_cut_uses_orientation_and_optical_measurements():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('follicles')<list(steps).index('cropped')
    assert {'cropped.py','shear.py','shear.json'}<={p.name for p in steps['cropped'].files}
    assert all(p.is_file() for p in steps['cropped'].files)


def test_width_control_uses_separate_checkpoint():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('cropped')<list(steps).index('windows')
    assert {'windows.py','windows.json'}<={p.name for p in steps['windows'].files}
    assert all(p.is_file() for p in steps['windows'].files)


def test_angular_visibility_and_room_illumination_links():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('windows')<list(steps).index('room')
    assert {'shadow_rays.py','probe_shadow.py','recovered_room.py','wall_nodes.py','backdrop.json',
            'irradiance.py','irradiance.json','shadow-rays.json'}<={p.name for p in steps['room'].files}
    assert all(p.is_file() for p in steps['room'].files)


def test_local_optical_response_and_contour_own_complete_inputs():
    from scripts.pipeline import feedback_stages
    stages={s.label:s for s in feedback_stages()}
    assert list(stages).index('room')<list(stages).index('motion')<list(stages).index('contour_fit')<list(stages).index('dermis')
    assert {'lip_contour.py','lip-contour.json'}<={f.name for f in stages['contour_fit'].files}
    assert {'spatial_pbr.py','dermis.py','spatial-pbr.json','probe_spatial.py'}<={f.name for f in stages['dermis'].files}
    assert all(p.is_file() for p in stages['dermis'].files)


def test_iterative_series_can_include_three_digits_without_aliasing(tmp_path):
    from scripts.pipeline import versions
    for k in ['p09_other','p97_studio','p112_lips','p100_new','p99_eyes','p1000_more']:
        (tmp_path/k).mkdir()
    assert {p.name for p in versions(tmp_path,99,113,[])}=={'p99_eyes','p100_new','p112_lips'}


def test_real_material_uses_real_surface_differences_then_detail():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    names=list(table)
    assert names.index('dermis')<names.index('slopes')<names.index('lip_relief')<names.index('canthus')
    for k,needed in [('slopes',{'measured-depth.json','measured_depth.py','probe_shape.py'}),
                     ('lip_relief',{'striations.py','striations.json'}),
                     ('canthus',{'canthal.py','canthal.json'})]:
        assert needed<={p.name for p in table[k].files}
        assert all(f.is_file() for f in table[k].files)


def test_restricted_oral_update_has_its_own_recoverable_state():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('oral')>list(table).index('canthus')
    assert {'oral-tone.json','oral_tone.py'}<={p.name for p in table['oral'].files}


def test_temple_transition_is_applied_to_the_final_registered_cage():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('sideburn')>list(table).index('oral')
    assert {'sideburn.json','sideburn.py'}<={p.name for p in table['sideburn'].files}


def test_iterative_hair_positioning_is_linked_to_the_skin_and_hairline():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('guides')>list(steps).index('sideburn')
    assert {'strand-inverse.json','strand_inverse.py','finesse.py'}<={f.name for f in steps['guides'].files}


def test_frame_shadow_and_rolled_seat_follow_assembled_eyes_and_hair():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('wire_depth')>list(steps).index('guides')
    assert {'rim-section.json','rim_section.py'}<={f.name for f in steps['wire_depth'].files}


def test_joint_light_and_skin_get_one_auditable_proposal():
    from scripts.pipeline import feedback_stages
    steps={s.label:s for s in feedback_stages()}
    assert list(steps).index('joint')>list(steps).index('wire_depth')
    assert {'joint-transport.json','radiant.py','probe_penumbra.py','probe_spatial.py'}<={f.name for f in steps['joint'].files}


def test_standalone_iris_tracker_follows_spatial_and_light_solution():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('fixation')>list(table).index('joint')
    assert {'lens-attention.json','lens_attention.py','probe_gaze.py'}<={f.name for f in table['fixation'].files}


def test_lashes_are_checked_with_actual_gaze_rotation():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('lashes')>list(table).index('fixation')
    assert {'cilia.json','cilia.py','probe_cilia.py'}<={f.name for f in table['lashes'].files}


def test_haro_control_and_final_detail_are_versioned_separately_from_fitted_pigment():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('microsurface')>list(table).index('lashes')
    assert {'skin_relief.py','mold.json','mold-probe.json','papillary.py','probe_mold.py','build_data.py'}<={
            f.name for f in table['microsurface'].files}


def test_hair_scattering_is_tested_after_microdetail():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('cuticle')>list(table).index('microsurface')
    assert {'groom-fit.json','groom_fit.py','probe_groom.py'}<={f.name for f in table['cuticle'].files}


def test_joint_backtracking_tracks_second_set_of_probes():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('rebalance')>list(table).index('cuticle')
    assert {'rebalance.py','rebalance.json'}<={p.name for p in table['rebalance'].files}
    assert '22_relight' in [p.name for p in table['rebalance'].managed()]


def test_window_basis_is_immutable_across_camera_fits():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('glazing')>list(table).index('rebalance')
    assert {'probe_glass.py','probe_panels.py','window_fit.py','window-fit.json','detailed.py'}<={
               p.name for p in table['glazing'].files}


def test_optical_tissue_has_material_and_geometry_probes():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('stroma')>list(table).index('glazing')
    assert {'iris_nodes.py','stroma.py','stroma.json','probe_stroma.py'}<={p.name for p in table['stroma'].files}


def test_nose_motion_checks_include_calibration_and_both_sculpt_bakes():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('alar')>list(table).index('stroma')
    assert {'wing_light.py','probe_region.py','wing-light.json'}<={p.name for p in table['alar'].files}
    assert '23_alar' in [p.name for p in table['alar'].managed()]


def test_final_line_registration_has_an_independent_measurement():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('registered')>list(table).index('alar')
    assert {'centered_guides.py','probe_bare.py','centered-guides.json'}<={p.name for p in table['registered'].files}


def test_visible_follicle_footprints_before_pigment():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    order=list(table)
    assert order.index('whiskers')<order.index('footprints')<order.index('membrane')
    assert {'whisker_field.py','probe_population.py'}<={p.name for p in table['whiskers'].files}
    assert '24_registration' in [p.name for p in table['footprints'].managed()]
    assert {'membrane.py','membrane.json'}<={p.name for p in table['membrane'].files}


def test_registered_bands_plateau_then_displaced_surface_then_lighting():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    labels=list(table)
    assert labels.index('membrane')<labels.index('variation')<labels.index('depth_field')<labels.index('incident')
    assert {'residual_series.py','residual-series.json'}<={p.name for p in table['variation'].files}
    assert {'probe_tilt.py','slope-stereo.json','slope_stereo.py'}<={p.name for p in table['depth_field'].files}
    assert {'spotlight.py','probe_spot.py','spotlight.json','detailed.py'}<={p.name for p in table['incident'].files}
    assert '26_incident' in [p.name for p in table['incident'].managed()]


def test_wet_fold_visibility_uses_original_lens_and_eyelid_depth_after_pigment():
    from scripts.pipeline import feedback_stages
    stages={s.label:s for s in feedback_stages()}
    assert list(stages).index('lid_margin')<list(stages).index('lake')
    assert {'duct.py','duct.json','detailed.py','trace_reflection.py'}<={f.name for f in stages['lake'].files}


def test_lash_curves_are_contact_checked_after_tear_repair():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    assert list(table).index('lake')<list(table).index('lower_lash')
    assert {'lid_sweep.py','probe_cilia.py','lid-sweep.json'}<={p.name for p in table['lower_lash'].files}


def test_jpeg_prior_is_separate_from_registered_colour_change():
    from scripts.pipeline import feedback_stages
    table={s.label:s for s in feedback_stages()}
    order=list(table)
    assert order.index('lower_lash')<order.index('codec_prior')<order.index('deblocked')
    assert {'codec_prior.py','fbcnn.py','codec-prior.json'}<={p.name for p in table['codec_prior'].files}
    assert '28_compression' in [p.name for p in table['codec_prior'].managed()]
    assert {'deblocked_skin.py','deblocked.json','probe_mapping.py'}<={p.name for p in table['deblocked'].files}


def test_bulk_hash_preserves_byte_checks_when_sizes_and_mtimes_match(tmp_path):
    import os
    from scripts.journal import Journal
    p=tmp_path/'outputs'
    p.mkdir()
    files=[p/('shot%03d.bin'%i) for i in range(14)]
    for i,path in enumerate(files):
        path.write_bytes(bytes([i])*5912)
    book=Journal(tmp_path)
    a=book.hashes(files,workers=1)
    b=book.hashes(files,workers=4)
    assert a==b and list(b)==[str(k.relative_to(tmp_path)) for k in files]
    book.start('shots','layer')
    book.finish('shots',files,dict(ok=True))
    assert book.valid('shots','layer')
    f=files[7]
    old=f.stat()
    f.write_bytes(b'X'*old.st_size)
    os.utime(f,ns=(old.st_atime_ns,old.st_mtime_ns))
    assert not book.valid('shots','layer')
    assert book.hashes(files,workers=4)!=a


@pytest.mark.parametrize('issue',['open','stat','digest'])
def test_transient_parallel_read_must_be_confirmed_before_rebuilding(tmp_path,monkeypatch,issue):
    from scripts.journal import Journal
    book=Journal(tmp_path)
    file=tmp_path/'plate.png'
    file.write_bytes(b'first frame')
    book.start('work','key')
    book.finish('work',[file],dict(ok=True))
    original=book.hashes
    workers_used=[]
    def once(paths,workers=None):
        workers_used.append(workers)
        if len(workers_used)==1:
            if issue=='open':
                raise OSError('temporarily inaccessible')
            if issue=='stat':
                raise ValueError('changed while reading')
            return {'plate.png':dict(bytes=11,sha256='0'*64)}
        return original(paths,workers)
    monkeypatch.setattr(book,'hashes',once)
    assert book.valid('work','key')
    assert workers_used==[None,1]
    file.write_bytes(b'other frame')
    assert not book.valid('work','key')
    assert workers_used[-1]==1
