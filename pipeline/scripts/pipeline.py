"""Run gated stages against content hashes, with recoverable per-stage archives."""
import os, sys, argparse, fcntl, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from .common import DATA,ROOT,CP,OUT,REPORT,TEX,MODELS,BLENDER,CONFIG,read,write,digest
from .journal import Journal,signature
from .runtime import python,blender,execute


@dataclass
class Stage:
    label:str
    action:Callable
    validate:Callable
    managed:Callable
    files:list
    settings:dict


def run(stages,base=DATA,to=None,restart=None):
    store=Journal(base)
    labels=[stage.label for stage in stages]
    end=labels.index(to) if to else len(labels)-1
    force=labels.index(restart) if restart else len(labels)
    if restart and force>end:
        raise ValueError('Requested restart occurs after terminal stage')
    from .resume_verified import for_run
    checker=for_run(store,labels[:end+1],restart)
    upstream=None
    for index,s in enumerate(stages[:end+1]):
        key=signature(upstream,s.settings,s.files)
        if index<force and checker.valid(s.label,key):
            print('✓ recent check' if getattr(checker,'reused',False) else '✓ verified',s.label,flush=True)
        else:
            if index>=force or not store.resumable(s.label,key):
                store.archive(s.managed())
            store.start(s.label,key)
            print('▶',s.label,flush=True)
            s.action()
            paths,summary=s.validate()
            store.finish(s.label,paths,summary)
            print('✓ completed',s.label,flush=True)
        # The dependency stamp includes output hashes. If a repaired or rerun stage
        # differs, even with identical configuration, stale descendants will not load.
        upstream=signature(key,store.tasks[s.label]['products'],[])
    return store


def files_in(*targets):
    files=[]
    for path in targets:
        if path.is_dir():
            files.extend(p for p in sorted(path.rglob('*')) if p.is_file()
                         and p.suffix not in ('.log','.tmp','.blend1') and not p.name.endswith('.stats.json'))
        else:
            files.append(path)
    return files


def step(name,action,check,cleanup,modules,keys=(),extra=(),settings=None):
    values={k:CONFIG[k] for k in keys}
    values.update(settings or {})
    files=[ROOT/'scripts'/(f+'.py') for f in modules.split()]
    return Stage(name,action,check,cleanup,files+list(extra),values)


def checkpoints(name):
    folder=CP/name
    proof=read(folder/'verification.json')
    operations=read(folder/'changes.json')
    if (proof['model_sha256']!=digest(folder/operations['model']) or
            proof['render_sha256']!=digest(folder/operations['render'])):
        raise ValueError('Checkpoint verification mismatch '+name)
    return files_in(folder),dict(objective=operations['measured_objective'],size=proof['resolution'])


def geometry(label,name,module,task=()):
    def action():
        python(label,module,*task)
        blender(label+'-proof','clay',name)
        python(label+'-check','milestones',name)
    return step(label,action,lambda:checkpoints(name),lambda:[CP/name],
                module+' scene clay camera face_model milestones evaluate raster regions',
                ['fit','seed'])


def host_check():
    row=read(REPORT/'environment.json')
    dev=row['render']['cycles']
    if dev not in ('CPU','HIP') or not row['memory_bytes']:
        raise ValueError('Environment probe failed')
    return [REPORT/'environment.json',REPORT/f'cycles-{dev.lower()}.png'],row['render']


def photo_check():
    from .analyze_photos import selected
    data=selected()
    if not data or any(o['pts'].shape[0]<468 or o['row']['sha256']!=digest(ROOT/o['row']['file']) for o in data):
        raise ValueError('Missing landmarks or changed input')
    return [REPORT/'photos.json',REPORT/'photo_analysis.md',*REPORT.glob('landmarks_*.png'),
            *files_in(CP/'photos')],dict(usable_views=len(data))


def surfaces_check():
    import numpy as np
    from .milestones import image_check
    folder=CP/'04_surface'
    table=read(folder/'resolution.json')
    for label,meta in table.items():
        with np.load(folder/(label+'.npz')) as geo:
            if (geo['q'].shape!=(meta['quads'],4) or len(geo['v'])!=meta['vertices']
                or not np.isfinite(geo['v']).all() or not np.isfinite(geo['uv']).all()):
                raise ValueError('Invalid subdivision or UV field')
    for i in range(len(read(REPORT/'photos.json')['selected'])):
        image_check(folder/f'illumination_{i}.png')
    if not 20000<=table['view0_level1']['quads']<=100000 or table['view0_level4']['quads']<1000000:
        raise ValueError('Invalid surface resolution')
    return [p for p in files_in(folder) if p.name!='sculpt_mm.npy'],table


def material():
    python('material','generate_textures')
    blender('skin','build_skin_material')
    python('skin-check','milestones','05_skin')


def skin_maps():
    return [TEX/(k+'.png') for k in ('base_color','displacement','frame','lip','micro_normal',
           'normal','observation','relief_photo','relief_procedural','roughness','specular',
           'subsurface','visibility')]


def material_check():
    paths,summary=checkpoints('05_skin')
    return (paths+skin_maps()+[REPORT/'skin.json',CP/'04_surface/sculpt_mm.npy'],summary)


def features():
    python('features','features')
    blender('optics','feature_proof')
    python('optics-check','milestones','06_features')


def feature_maps():
    return [TEX/f'{part}_{side}.png' for part in ('iris','sclera') for side in 'RL']


def feature_check():
    paths,summary=checkpoints('06_features')
    return paths+feature_maps(),summary


def groom_check():
    import numpy as np
    folder=CP/'07_groom'
    table=read(folder/'groom.json')
    for label,row in table.items():
        with np.load(folder/(label+'.npz')) as data:
            if not row['count'] or not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError('Invalid strands '+label)
    return files_in(folder),table


WORK=CP/'feedback'


def versions(folder,first,last,tags):
    import re
    result=[]
    for path in sorted(folder.glob('*')):
        match=re.fullmatch('p([0-9]{2,3})_[a-z0-9_]+',path.name)
        if path.is_dir() and ((match and first<=int(match.group(1))<=last) or any(
                         re.fullmatch(re.escape(prefix)+'_[0-9]{2}',path.name) for prefix in tags)):
            result.append(path)
    return result


def round_products(folders):
    from .feedback import verify_round
    products=[]
    for folder in folders:
        verify_round(folder)
        if 'result' not in read(folder/'changes.json'):
            raise ValueError('Unscored candidate '+folder.name)
        products.extend(files_in(folder))
    return products


def use_search(base,tag):
    return tag!='diffuse' or read(base/'11_illumination/calibration.json')['compatible']


def family(label,command,selector,begin,end,tags,modules,configs=(),extra=(),keys=(),dependencies=()):
    def folders():
        return versions(WORK,begin,end,tags)
    def necessary(for_archive=False):
        searches=[WORK/(tag+'_search.json') for tag in tags if tag!='round'
                  and (for_archive or use_search(CP,tag))]
        return [WORK/selector,*searches,*extra]
    def cleanup():
        return [*folders(),*necessary(True)]
    def verify():
        from .feedback import verify_round
        result=read(WORK/selector)
        best=WORK/result['best']
        metric=verify_round(best)
        versions_here=folders()
        no_priors=(label=='restore' and not use_search(CP,'diffuse') and
                   not read(CP/'12_normals/validation.json')['compatible'])
        if not versions_here and not no_priors and not result.get('skipped'):
            raise ValueError('No Blender candidates in this search')
        if label!='feedback':
            cfg=read(best/'params.json')['material']
            high=CP/cfg.get('bake_dir','09_sculpt')
            if not cfg.get('rebaked') or read(high/'topology.json')['delta_sha']!=digest(best/'delta.npy'):
                raise ValueError('Selected asset does not have matching sculpt')
        return (round_products(versions_here)+files_in(*necessary()),
                dict(renders=len(versions_here),selected=best.name,loss=metric['loss'],
                     identity=metric['identity_cosine']))
    return step(label,lambda:python(label,command),verify,cleanup,
                modules,['seed',*keys],[ROOT/'configs'/(f+'.json') for f in configs]+list(dependencies))


def auxiliary(label,module,name,record,keys,dependencies=(),scripts=''):
    folder=CP/name
    def verify():
        meta=read(folder/record)
        if not meta['compatible'] and 'fallback' not in meta:
            # Structural or statistical gate rejected the signal. A controlled
            # no-op is preferable to using it as a shape constraint.
            reason=meta.get('reason','Consistency test failed')
            print('Prior excluded:',label,reason,flush=True)
        if meta['compatible']:
            need={'depth':['field.npy','network.json'],
                  'illumination':['observed.npz','rendered.npz','network.json'],
                  'normals':['integrated.npz','network.json'],
                  'materials':['observed.npz','rendered.npz','network.json'],
                  'motion':[f"active/{meta.get('selected')}/lips.npz"]}[label]
            if any(not (folder/p).is_file() for p in need):
                raise ValueError('Incomplete prior '+label)
        return files_in(folder),dict(compatible=meta['compatible'],
            reason=meta.get('failure',meta.get('reason')),parent=meta.get('parent'))
    return step(label,lambda:python(label,module),verify,lambda:[folder],
                module+' '+scripts,[*keys,'seed'],dependencies)


def check_rays():
    folder=CP/'24_registration'
    data=read(folder/'measurements.json')
    if not data['pass'] or any(data[k]!=digest(folder/(k+'.npz')) for k in ('registered','visibility')):
        raise ValueError('The displaced skin does not match the registered UV correspondence')
    return files_in(folder),dict(reprojected=data['regions']['surface'],control=data['fitted_pixels'])


def codec_check():
    from .codec_prior import BASE,compatible
    data=read(BASE/'prior.json')
    if not data['active']:
        return files_in(BASE),dict(active=False,reason=data.get('reason','No reduction in the grid signature'))
    if (not compatible(data['start'],data['finish']) or data['sha']!=digest(BASE/'guidance.npz') or
            data['inference']['sha']!=digest(BASE/'estimated.npy') or
            data['inference']['request_sha']!=digest(BASE/'inference_request.json') or
            data['weights']['sha256']!=digest(MODELS/'fbcnn'/data['weights']['name'])):
        raise ValueError('Unverified compression model or estimates')
    return files_in(BASE),dict(active=True,device=data['inference']['device'],
        boundary_ratio=[data[k]['ratio'] for k in ('start','finish')])


def feedback_stages():
    # Match saddle.target(): per-photo measurements are optional and private.
    nose_measurement = ROOT/'configs/optical-targets/nose-rest.json'
    nose_targets = [nose_measurement] if nose_measurement.is_file() else []
    from .curved_trim import stage as curved_trim_stage
    from . import chin_variant,root_pigment,secondary_fibres,vestibule
    from . import nested_turn,temple_taper,temple_grade,temple_blend,canthal_transfer
    from .capture_review import stage as selection_stage
    from .cross_scale import stage as scale_stage
    return [
        family('feedback','feedback','search.json',0,0,['round'],
               'feedback light_probes build_blender_scene',configs=['look'],keys=['feedback']),
        auxiliary('depth','depth_prior','depth','check.json',['depth'],scripts='neural_depth'),
        family('polish','polish','polished.json',1,13,['clear','photo'],
            'polish local_fit correct_surface optical_fit intrinsic radiance probe_dome strand_fit '
            'anatomy finish_skin appearance attribution skin_correction sculpt_surface final_bake mesh_audit studio',
            configs=['polish','illumination','shadow_lights','studio'],extra=[CP/'09_sculpt']),
        auxiliary('illumination','intrinsic_light','11_illumination','calibration.json',['iid'],
            dependencies=[ROOT/'configs/iid-weights.json',ROOT/'requirements-lighting.txt'],scripts='neural_iid vision_tasks'),
        auxiliary('normals','normal_prior','12_normals','validation.json',['normals'],
            dependencies=[ROOT/'configs/normal-weights.json'],scripts='neural_iid intrinsic_light vision_tasks'),
        family('restore','advanced','advanced.json',14,17,['diffuse'],
               'advanced reflectance shape_light',configs=['restoration']),
        family('finish','finish','finished.json',18,24,[],
               'finish cast_light probe_occluder groom_evidence ocular_fit optical_scene dermal_solver',
               configs=['restoration']),
        family('fidelity','fidelity','fidelity.json',25,28,['tone'],
               'fidelity transport periocular probe_ocular tissue_shape pigment',configs=['skylight','precision']),
        family('style','style','style.json',29,31,[],
               'style hair_density coverage translucency probe_fibres',configs=['style']),
        family('detail','detail','detail.json',32,35,[],
               'detail cast_relief lateral penumbra probe_penumbra',configs=['detail','penumbra']),
        family('character','character','character.json',36,40,[],
               'character vertex refitter glints trace_reflection vermilion eyelid',configs=['optical','window']),
        family('aperture','aperture','aperture.json',41,50,[],
               'aperture room lash_fit corneal temples probe_returns probe_glints eyelight arch '
               'clear_eye local_density bevel inlay',configs=['room','incident','eyelight','fibre','arch',
                                                        'crop','clear_eye','guides','bevel','inlay']),
        auxiliary('materials','appearance_prior','17_material','validation.json',['appearance'],
            dependencies=[ROOT/'configs/appearance-weights.json'],scripts='neural_iid intrinsic_light vision_tasks'),
        family('structure','structure','structure.json',51,56,[],
               'structure hidden_groom nasal cartilage whisker finishing anchor gauge',
               configs=['hidden','nasal','cartilage','whisker','anchor','gauge']),
        family('ocular','ocular','ocular.json',57,60,[],
               'ocular conjunctiva lid_fan aperture_light probe_slats',
               configs=['conjunctiva','lid_fan','slats','guarded']),
        family('tissue','tissue','tissue.json',61,62,[],
               'tissue surface_response probe_response microrelief epidermis probe_grain',
               configs=['response','microrelief']),
        family('capture','capture','capture.json',63,64,[],
               'capture practicals probe_penumbra sensor probe_sensor',configs=['practicals','sensor']),
        family('refinement','refinement','refinement.json',65,66,[],
               'refinement orbital complexion appearance_metrics patch_network',
               configs=['orbital','complexion','appearance-metrics']),
        family('follicles','follicles','follicles.json',67,68,[],
               'follicles filament_fit filament',configs=['filament']),
        family('cropped','cropped','cropped.json',69,69,[],
               'cropped shear',configs=['shear']),
        family('windows','windows','windows.json',70,71,[],
               'windows',configs=['windows']),
        family('room','recovered_room','recovered_room.json',72,73,[],
               'recovered_room shadow_rays probe_shadow irradiance backdrop wall_nodes',
               configs=['shadow-rays','irradiance','backdrop'],extra=[CP/'19_shadow_angles']),
        auxiliary('motion','motion_check','20_correspondence','validation.json',[],
            dependencies=[ROOT/'configs/correspondence.json'],scripts='flow_worker correspondence'),
        family('contour_fit','lip_contour','contour_fit.json',74,74,[],
              'lip_contour',configs=['lip-contour']),
        family('dermis','dermis','dermis.json',75,75,[],
               'dermis spatial_pbr probe_spatial',configs=['spatial-pbr']),
        family('slopes','measured_depth','slopes.json',76,76,[],
               'surface_pass measured_depth probe_shape',configs=['measured-depth']),
        family('lip_relief','striations','lip_relief.json',77,77,[],
               'striations',configs=['striations']),
        family('canthus','canthal','canthus.json',78,78,[],
               'canthal',configs=['canthal']),
        family('oral','oral_tone','oral.json',79,79,[],
               'oral_tone',configs=['oral-tone']),
        family('sideburn','sideburn','sideburn.json',80,80,[],
               'sideburn',configs=['sideburn']),
        family('guides','finesse','guides.json',81,83,[],
               'finesse strand_inverse',configs=['strand-inverse'],
               extra=[WORK/'guide_brows.json',WORK/'guide_stubble.json']),
        family('wire_depth','rim_section','wire_depth.json',84,84,[],
               'rim_section',configs=['rim-section']),
        family('joint','radiant','joint.json',85,85,[],
               'radiant probe_penumbra probe_spatial',configs=['joint-transport']),
        family('fixation','lens_attention','fixation.json',86,86,[],
               'lens_attention probe_gaze',configs=['lens-attention']),
        family('lashes','cilia','lashes.json',87,87,[],
               'cilia probe_cilia',configs=['cilia']),
        family('microsurface','papillary','microsurface.json',88,88,[],
               'skin_relief build_data papillary probe_mold',configs=['mold','mold-probe'],extra=[CP/'21_molds']),
        family('cuticle','groom_fit','cuticle.json',89,91,[],
               'groom_fit probe_groom',configs=['groom-fit'],
               extra=[WORK/'brow_scattering.json',WORK/'beard_scattering.json']),
        family('rebalance','rebalance','rebalance.json',92,92,[],
               'rebalance',configs=['rebalance'],extra=[CP/'22_relight']),
        family('glazing','window_fit','glazing.json',93,93,[],
               'probe_glass probe_panels detailed window_fit',configs=['window-fit']),
        family('stroma','stroma','stroma.json',94,94,[],
               'iris_nodes stroma probe_stroma',configs=['stroma']),
        family('alar','wing_light','alar.json',95,95,[],
               'wing_light probe_region binocular registered_variant',configs=['wing-light','binocular'],extra=[CP/'23_alar',WORK/'binocular.json']),
        family('registered','centered_guides','registered.json',96,98,[],
               'centered_guides probe_bare',configs=['centered-guides'],
               extra=[WORK/'registered_brows.json',WORK/'registered_beard.json']),
        family('whiskers','whisker_field','whiskers.json',99,99,[],
               'whisker_field probe_population',configs=['whisker-field']),
        step('footprints',lambda:python('footprints','ray_map'),check_rays,
             lambda:[CP/'24_registration'],'ray_map probe_mapping',[],[ROOT/'configs/ray-map.json']),
        family('membrane','membrane','membrane.json',100,100,[],
               'membrane',configs=['membrane'],extra=[CP/'25_material']),
        family('variation','residual_series','variation.json',101,105,[],
               'residual_series',configs=['residual-series']),
        family('depth_field','slope_stereo','depth_field.json',106,106,[],
               'slope_stereo probe_tilt',configs=['slope-stereo']),
        family('incident','spotlight','incident.json',107,107,[],
               'spotlight probe_spot detailed',configs=['spotlight'],extra=[CP/'26_incident']),
        family('pinna','pinna_surface','pinna.json',108,108,[],
               'pinna_surface',configs=['pinna-surface','cartilage']),
        family('helix','helix','helix.json',109,109,[],
               'helix',configs=['helix']),
        family('ear_tone','ear_tone','ear_tone.json',110,110,[],
               'ear_tone surface_atlas',configs=['ear-tone']),
        family('nape','occipital','occipital.json',111,111,[],
               'occipital probe_occipital',configs=['occipital']),
        family('lid_margin','lid_margin','margin.json',112,112,[],
               'lid_margin',configs=['lid-margin']),
        family('lake','duct','conjunctiva.json',113,113,[],
               'duct detailed trace_reflection',configs=['duct']),
        family('lower_lash','lid_sweep','lower_lash.json',114,114,[],
               'lid_sweep probe_cilia',configs=['lid-sweep']),
        step('codec_prior',lambda:python('codec_prior','codec_prior'),codec_check,
             lambda:[CP/'28_compression'],'codec_prior fbcnn',[],[ROOT/'configs/codec-prior.json']),
        family('deblocked','deblocked_skin','deblocked.json',115,115,[],
               'deblocked_skin probe_mapping ray_map',configs=['deblocked','ray-map']),
        family('spectrum','frequency','spectrum.json',116,116,[],
               'frequency probe_frequency plates',configs=['frequency'],extra=[CP/'29_spectrum']),
        family('saddle','saddle','saddle.json',117,117,[],
               'saddle detailed anchor',configs=['nose-rest']+(['optical-targets/nose-rest']
               if (ROOT/'configs/optical-targets/nose-rest.json').is_file() else [])),
        family('ear_hook','ear_hook','ear_hook.json',118,118,[],
               'ear_hook saddle detailed',configs=['ear-hook']),
        family('stubble','stubble','stubble.json',119,119,[],
               'stubble anchor lash_fit',configs=['stubble']),
        family('ostia','ostia','ostia.json',120,120,[],
               'ostia stubble surface_atlas final_bake',configs=['ostia','anchor']),
        family('whisker_response','cuticle','whisker_response.json',121,121,[],
               'cuticle probe_groom groom_fit stubble',configs=['cuticle']),
        family('labial','labial','labial.json',122,122,[],
               'labial probe_labial surface_atlas plates',configs=['labial'],extra=[CP/'30_labial']),
        family('rim_key','rim_light','rim_key.json',123,123,[],
               'rim_light spotlight probe_shadow probe_spot practicals irradiance rim_section',
               configs=['rim-light'],extra=[CP/'31_rim_incidence']),
        family('annulus','iris_profile','annulus.json',124,124,[],
               'iris_profile lens_attention probe_gaze glare periocular probe_ocular',
               configs=['iris-profile'],extra=[CP/'32_limbus']),
        family('depth_response','portrait_depth','depth_response.json',125,125,[],
               'portrait_depth david david_infer probe_head transfer_relief registered_variant normal_prior '
               'anchor saddle sculpt_surface final_bake probe_shape',configs=['portrait-depth','david'],
               extra=[CP/'33_portrait_depth'],dependencies=[ROOT/'requirements-david.lock']),
        family('lash_origin','lash_origin','lash_origin.json',126,126,[],
               'lash_origin anchor lash_fit probe_cilia cilia periocular',configs=['lash-origin'],extra=[CP/'34_lash_origin']),
        family('mount','mount','mount.json',127,127,[],
               'mount probe_mount assembly ear_hook saddle detailed anchor stability',configs=['ear-hook','mount','stability'],
               extra=[CP/'35_frame_mount']),
        family('codes','coded_fibres','codes.json',128,128,[],
               'coded_fibres strand_codes probe_codes hair_density stubble filament_fit',
               configs=["strand-codes","pale-response"]),
        family('tangent_field','tangent_field','tangent_field.json',129,129,[],
               'tangent_field probe_transfer frequency microrelief slope_stereo ray_map build_data',
               configs=["tangent-field","crosslight"]),
        family('balance','spectral_balance','balance.json',130,130,[],
               'spectral_balance rim_light rim_section spotlight irradiance practicals complexion',
               configs=["spectral-balance","rim-light"]),
        family('postauricular','postauricular','postauricular.json',131,131,[],
               'postauricular surface_contact anchor probe_mount mount ear_hook saddle stability',
               configs=["mount","ear-hook","stability"],extra=[CP/'37_support']),
        family('incidence','wet_reflections','incidence.json',132,132,[],
               'wet_reflections probe_incidence probe_glass trace_reflection detailed window_fit transport',
               configs=["wet-reflections","window-fit"],extra=[CP/'36_returns']),
        family('mount_pair','mount_pair','mount_pair.json',133,133,[],
               'mount_pair probe_repeats postauricular surface_contact anchor probe_mount mount ear_hook saddle stability',
               configs=["mount-pair","mount","ear-hook","stability"],extra=[CP/'38_support_controls']),
        family('brow_paths','brow_paths','brow_paths.json',134,134,[],
               'brow_paths brow_tracks probe_tracks centered_guides probe_bare groom_fit strand_inverse hair_density anchor surface_contact lash_fit',
               configs=["brow-paths","anchor"]),
        family('ocular_lighting','ocular_lighting','ocular_lighting.json',135,135,[],
               'ocular_lighting specular_fit probe_coatings fibre_optics wet_reflections probe_incidence probe_glass detailed window_fit transport',
               configs=["ocular-lighting","wet-reflections","window-fit"]),
        family('shadow_constraints','shadow_constraints','shadow_constraints.json',136,136,[],
               'shadow_constraints spectral_balance rim_light rim_section spotlight irradiance practicals complexion',
               configs=["shadow-constraints","spectral-balance","rim-light"]),
        family('reflection_colour','reflection_colour','reflection_colour.json',137,137,[],
               'reflection_colour ocular_lighting specular_fit probe_coatings wet_reflections fibre_optics detailed',
               configs=["reflection-colour","ocular-lighting","wet-reflections","window-fit"]),
        family('crown_fit','crown_fit','crown_fit.json',138,138,[],
               'crown_fit probe_crown cuticle residual_series shear surface_contact anchor centered_guides probe_bare lash_fit',
               configs=["crown-fit","anchor","cuticle"]),
        family('wire_profile','wire_profile','wire_profile.json',139,139,[],
               'wire_profile frame_section probe_frame bevel postauricular probe_mount mount rim_section complexion fibre_optics',
               configs=["wire-profile","mount"]),
        family('scalp_match','scalp_match','scalp_match.json',140,140,[],
               'scalp_match crown_fit probe_crown surface_contact anchor lash_fit complexion appearance_metrics patch_network',
               configs=["scalp-match","appearance-metrics","crown-fit","anchor"]),
        family('whorl_fit','whorl_fit','whorl_fit.json',141,141,[],
               'whorl_fit probe_whorl brow_tracks hair_density lash_fit anchor centered_guides coded_fibres groom_fit surface_contact coverage filament_fit probe_bare',
               configs=["whorl-fit","shaft-contrast","anchor"]),
        family('flanks','flanks','flanks.json',142,142,[],
               'flanks probe_flanks probe_spot probe_shadow rim_light spotlight spectral_balance shadow_constraints irradiance practicals ray_map transport complexion',
               configs=["flanks","flank-solve","rim-light","spotlight","spectral-balance","practicals"]),
        family('waterline','waterline','waterline.json',143,143,[],
               'waterline probe_waterline probe_lid_rays probe_mapping probe_tarsus lid_margin surface_atlas ray_map eyelid complexion transport coverage raster',
               configs=["waterline","limbal-transfer","lid-margin","ray-map"]),
        family('lacrimal','lacrimal','lacrimal.json',144,144,[],
               'lacrimal probe_lacrimal build_eyes canthal duct trace_reflection waterline complexion transport',
               configs=["lacrimal","duct","canthal","waterline","limbal-transfer"]),
        family('brow_albedo','brow_albedo','brow_albedo.json',145,145,[],
               'brow_albedo coded_fibres strand_codes probe_codes coverage hair_density filament_fit groom_fit anchor complexion transport',
               configs=["brow-albedo","strand-codes","pale-response"]),
        family('epithelium','epithelium','epithelium.json',146,146,[],
               'epithelium revision probe_epithelium canthal duct trace_reflection lacrimal waterline complexion',
               configs=["epithelium","lacrimal","duct","canthal","waterline","limbal-transfer"]),
        family('ocular_strips','ocular_strips','ocular_strips.json',147,147,[],
               'ocular_strips probe_strips revision probe_glass trace_reflection wet_reflections specular_fit practicals window_fit ocular_lighting waterline detailed optical_scene complexion regions transport',
               configs=["ocular-strips","wet-reflections","window-fit","ocular-lighting","waterline","limbal-transfer"]),
        family('bridge_fit','bridge_fit','bridge_fit.json',148,148,[],
               'bridge_fit revision probe_series optical_series camera trace_reflection practicals waterline complexion transport raster',
               configs=["bridge-fit","waterline","limbal-transfer"]),
        family('aperture_colour','aperture_colour','aperture_colour.json',149,149,[],
               'aperture_colour revision ocular_strips optical_series probe_series irradiance practicals waterline complexion transport',
               configs=["aperture-colour","ocular-strips","waterline","limbal-transfer"]),
        family('cheek_silhouette','cheek_silhouette','cheek_silhouette.json',150,150,[],
               'cheek_silhouette revision registered_variant transfer_relief sculpt_surface surfaces final_bake bake mesh_audit lash_fit coverage anchor mount probe_mount build_skin_material camera raster complexion',
               configs=["cheek-silhouette","anchor","mount"]),
        family('bristles','bristles','bristles.json',151,151,[],
               'bristles cheek_silhouette probe_series optical_series revision anchor coverage camera raster transport lash_fit complexion',
               configs=["bristles","cheek-silhouette","anchor","waterline","limbal-transfer"]),
        family('fibre_guard','fibre_guard','fibre_guard.json',152,152,[],
               'fibre_guard production_batches bristles cheek_silhouette probe_series optical_series revision anchor coverage camera raster transport lash_fit complexion',
               configs=["fibre-guard","batches","bristles","cheek-silhouette","anchor","waterline","limbal-transfer"]),
        family('direct_balance','direct_balance','direct_balance.json',153,153,[],
               'direct_balance probe_layers incident_layers revision complexion spectral_balance transport irradiance rim_light raster practicals regions',
               configs=["direct-balance","incident-layers","rim-light","appearance-metrics"]),
        family('shaft_density','shaft_density','shaft_density.json',154,154,[],
               'shaft_density bristles cheek_silhouette probe_series optical_series revision fibre_guard camera coverage lash_fit complexion',
               configs=["shaft-density","bristles","cheek-silhouette","fibre-guard","waterline","limbal-transfer"]),
        family('gloss','gloss','gloss.json',155,155,[],
               'gloss probe_spatial spatial_pbr probe_series optical_series revision ray_map probe_mapping complexion surface_atlas mesh_audit release_maps',
               configs=["gloss","spatial-pbr","ray-map","waterline","limbal-transfer"]),
        family('malar','malar','malar.json',156,156,[],
               'malar profile_layers probe_mapping cheek_silhouette production_batches studio photography publish registered_variant sculpt_surface transfer_relief final_bake revision anchor lash_fit coverage complexion mount ray_map mesh_audit',
               configs=["malar","batches","studio-search","studio","cheek-silhouette","anchor","ray-map","mount"]),
        family('scleral','scleral','scleral.json',157,157,[],
               'scleral probe_series probe_ocular optical_series gloss revision complexion iris_nodes regions',
               configs=["scleral","gloss","waterline","limbal-transfer"]),
        family('labial_light','labial_light','labial_light.json',158,158,[],
               'labial_light labial gloss scleral probe_spatial probe_series optical_series revision membrane ray_map probe_mapping complexion mesh_audit release_maps spatial_pbr whisker_field',
               configs=["labial-light","labial","gloss","scleral","membrane","ray-map","spatial-pbr","waterline","limbal-transfer"]),
        family('shaft_flow','shaft_flow','shaft_flow.json',159,159,[],
               'shaft_flow gloss probe_series optical_series revision anchor coverage camera lash_fit complexion whisker_field',
               configs=["shaft-flow","gloss","anchor","waterline","limbal-transfer"]),
        family('alar_edge','alar_edge','alar_edge.json',160,160,[],
               'alar_edge anatomy nasal probe_series optical_series revision cheek_silhouette anchor lash_fit coverage registered_variant transfer_relief mount complexion sculpt_surface mesh_audit',
               configs=["alar-edge","nasal","anchor","cheek-silhouette","waterline","limbal-transfer","mount"]),
        family('beard_cut','beard_cut','beard_cut.json',161,161,[],
               'beard_cut revision optical_series probe_series coverage anchor whorl_fit camera raster complexion transport regions whisker_field',
               configs=["beard-cut","whorl-fit","anchor","whisker-field"]),
        family('follicular','follicular','follicular.json',162,162,[],
               'follicular beard_cut labial_light probe_spatial revision optical_series probe_series coverage anchor whorl_fit camera raster ray_map probe_mapping complexion gloss transport regions spatial_pbr whisker_field mesh_audit',
               configs=["follicular","filament-return","beard-cut","ray-map","whorl-fit","anchor","whisker-field"]),
        family('brow_scatter','brow_scatter','brow_scatter.json',163,163,[],
               'brow_scatter brow_albedo probe_series optical_series revision coded_fibres strand_codes fibre_optics coverage anchor camera raster complexion hair_density transport regions',
               configs=["brow-scatter","brow-albedo","strand-codes","anchor","pale-response"]),
        family('beard_lustre','beard_lustre','beard_lustre.json',164,164,[],
               'beard_lustre follicular beard_cut revision optical_series probe_series labial_light camera anchor whorl_fit ray_map mesh_audit gloss complexion feedback spatial_pbr coverage whisker_field transport regions',
               configs=["beard-lustre","follicular","filament-return","beard-cut","whorl-fit","ray-map","anchor","whisker-field"]),
        family('sightline','sightline','sightline.json',165,165,[],
               'sightline frame_section optical_series probe_series revision wire_profile bevel practicals transport regions mount probe_mount anchor complexion camera raster',
               configs=["sightline","wire-profile","mount","anchor"]),
        family('brow_power','brow_power','brow_power.json',166,166,[],
               'brow_power brow_scatter brow_albedo probe_series optical_series revision coded_fibres strand_codes fibre_optics coverage anchor camera raster complexion hair_density transport regions',
               configs=["brow-power","brow-scatter","brow-albedo","strand-codes","anchor","pale-response"]),
        family('chin_return','chin_return','chin_return.json',167,167,[],
               'chin_return beard_lustre follicular beard_cut revision optical_series probe_series labial_light camera anchor whorl_fit ray_map mesh_audit gloss complexion feedback spatial_pbr coverage whisker_field transport regions',
               configs=["chin-return","beard-lustre","follicular","filament-return","beard-cut","whorl-fit","ray-map","anchor","whisker-field"]),
        family('soft_skin','soft_skin','soft_skin.json',168,168,[],
               'soft_skin skin_transport probe_skin_transport probe_spatial ray_map gloss labial_light revision complexion reflectance regions raster mesh_audit generate_textures irradiance release_maps incident_layers',
               configs=["soft-skin","skin-transport","ray-map"]),
        family('pigment_balance','pigment_balance','pigment_balance.json',169,169,[],
               'pigment_balance soft_skin skin_transport probe_skin_transport probe_spatial ray_map gloss labial_light revision complexion reflectance regions raster mesh_audit generate_textures irradiance release_maps incident_layers',
               configs=["pigment-balance","soft-skin","skin-transport","ray-map"]),
        family('uncovered','uncovered','uncovered.json',170,170,[],
               'uncovered probe_uncovered probe_uncovered_material probe_mapping ray_map probe_skin_transport skin_transport gloss labial_light soft_skin revision regions release_maps mesh_audit raster complexion production_batches',
               configs=["uncovered","skin-transport","soft-skin","ray-map","batches"]),
        family('temporal_crop','temporal_crop','temporal_crop.json',171,171,[],
               'temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom',
               configs=["temporal-crop","shaft-flow","anchor"]),
        family('palpebral','palpebral','palpebral.json',172,172,[],
               'palpebral probe_palpebral probe_lid_rays probe_mapping ray_map lid_margin waterline labial_light revision regions surface_atlas mesh_audit raster complexion production_batches transport',
               configs=["palpebral","waterline","limbal-transfer","lid-margin","ray-map"]),
        family('temple_density','temple_density','temple_density.json',173,173,[],
               'temple_density temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom',
               configs=["temple-density","temporal-crop","shaft-flow","anchor"]),
        family('hidden_skin','hidden_skin','hidden_skin.json',174,174,[],
               'hidden_skin uncovered probe_uncovered_material probe_uncovered skin_transport probe_skin_transport probe_mapping ray_map gloss labial_light palpebral revision regions release_maps mesh_audit raster complexion production_batches',
               configs=["hidden-skin","uncovered","skin-transport","ray-map","batches","palpebral"]),
        family('lid_continuity','lid_continuity','lid_continuity.json',175,175,[],
               'lid_continuity palpebral hidden_skin revision waterline probe_palpebral labial_light mesh_audit surface_atlas ray_map probe_mapping probe_lid_rays lid_margin regions transport raster complexion production_batches',
               configs=["lid-continuity","palpebral","hidden-skin","waterline","limbal-transfer","ray-map","lid-margin"]),
        family('scalp_colour','scalp_colour','scalp_colour.json',176,176,[],
               'scalp_colour palpebral hidden_skin lid_continuity optical_series probe_series revision waterline probe_palpebral labial_light mesh_audit surface_atlas ray_map probe_mapping regions transport raster complexion production_batches whisker_field probe_spatial',
               configs=["scalp-colour","labial-light","lid-continuity","palpebral","hidden-skin","waterline","ray-map"]),
        family('tufts','tufts','tufts.json',177,177,[],
               'tufts probe_tufts shaft_flow scalp_colour optical_series revision waterline gloss lash_fit anchor coverage transport camera complexion whisker_field regions raster production_batches',
               configs=["tufts","scalp-colour","shaft-flow","anchor","gloss","waterline","limbal-transfer"]),
        family('strand_bundle','strand_bundle','strand_bundle.json',178,178,[],
               'strand_bundle tufts probe_tufts shaft_flow scalp_colour optical_series revision waterline gloss lash_fit anchor coverage transport camera complexion whisker_field regions raster probe_series',
               configs=["strand-bundle","tufts","scalp-colour","shaft-flow","anchor","gloss","waterline","limbal-transfer"]),
        family('profile_transport','profile_transport','profile_transport.json',179,179,[],
               'profile_transport incident_layers probe_layers direct_balance irradiance practicals complexion regions transport raster revision',
               configs=["profile-transport","direct-balance","incident-layers"]),
        family('whisker_balance','facial_fibres','whisker_balance.json',180,180,[],
               'facial_fibres probe_facial_fibres strand_balance strand_bundle beard_cut brow_scatter coded_fibres anchor coverage camera regions transport tufts optical_series waterline revision complexion',
               configs=["strand-balance","strand-bundle","beard-cut","brow-scatter","tufts","waterline","anchor"]),
        family('brow_balance','brow_balance','brow_balance.json',181,181,[],
               'brow_balance facial_fibres probe_facial_fibres strand_balance strand_bundle beard_cut brow_scatter coded_fibres anchor coverage camera regions transport tufts optical_series waterline revision complexion',
               configs=["strand-balance","strand-bundle","beard-cut","brow-scatter","tufts","waterline","anchor"]),
        family('standoff','pantoscopic','standoff.json',182,182,[],
               'pantoscopic standoff probe_standoff shadow_profiles spectacle_shadow mount probe_mount wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection',
               configs=["pantoscopic","standoff","spectacle-shadow","mount","wire-profile","anchor"]),
        family('inclination','inclination','inclination.json',183,183,[],
               'inclination pantoscopic standoff probe_standoff shadow_profiles spectacle_shadow mount probe_mount wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection',
               configs=["inclination","pantoscopic","standoff","spectacle-shadow","mount","wire-profile","anchor"]),
        family('lash_arc','lash_arc','lash_arc.json',184,184,[],
               'lash_arc probe_lash_arc exposure_cache native_pass revision complexion probe_cilia probe_shadow anchor coverage lash_origin optical_series waterline camera regions trace_reflection',
               configs=["lash-arc","lash-origin","anchor"]),
        family('relay','relay','relay.json',185,185,[],
               'relay probe_relay exposure_cache native_pass pantoscopic standoff probe_standoff ocular_strips aperture_colour shadow_profiles spectacle_shadow mount probe_mount probe_glass wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection',
               configs=["relay","relay-light","pantoscopic","standoff","ocular-strips","aperture-colour","spectacle-shadow","mount","wire-profile","anchor"]),
        family('emitter_balance','emitter_balance','emitter_balance.json',186,186,[],
               'emitter_balance probe_emitter_balance incident_layers irradiance lash_arc transport relay probe_relay exposure_cache native_pass pantoscopic standoff probe_standoff ocular_strips aperture_colour shadow_profiles spectacle_shadow mount probe_mount probe_glass wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection',
               configs=["emitter-balance","emitter-guard","incident-layers","lash-arc","relay","relay-light","pantoscopic","standoff","ocular-strips","aperture-colour","spectacle-shadow","mount","wire-profile","anchor"]),
        family('frame_consensus','frame_consensus','frame_consensus.json',187,187,[],
               'frame_consensus probe_frame_consensus relay probe_relay exposure_cache native_pass pantoscopic standoff probe_standoff ocular_strips aperture_colour shadow_profiles spectacle_shadow mount probe_mount probe_glass wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection',
               configs=["frame-consensus","relay","relay-light","pantoscopic","standoff","ocular-strips","aperture-colour","spectacle-shadow","mount","wire-profile","anchor"]),
        family('frame_retest','frame_retest','frame_retest.json',188,188,[],
               'frame_retest probe_frame_retest frame_consensus relay probe_relay exposure_cache native_pass pantoscopic standoff probe_standoff ocular_strips aperture_colour shadow_profiles spectacle_shadow mount probe_mount probe_glass wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection',
               configs=["frame-retest","frame-consensus","relay","relay-light","pantoscopic","standoff","ocular-strips","aperture-colour","spectacle-shadow","mount","wire-profile","anchor"]),
        family('brow_separation','brow_separation','brow_separation.json',189,189,[],
               'brow_separation probe_brow_separation pigment_delta probe_pigment_delta skin_isolation probe_skin_isolation probe_relay native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["brow-separation","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('skin_phase','skin_phase','skin_phase.json',190,190,[],
               'skin_phase probe_skin_phase codec_prior pigment_delta probe_pigment_delta skin_isolation probe_skin_isolation probe_relay native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('glabella','glabella','glabella.json',191,191,[],
               'glabella probe_glabella skin_phase probe_skin_transport skin_transport probe_spatial pigment_delta probe_pigment_delta skin_isolation probe_skin_isolation probe_relay native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["glabella","skin-phase","skin-transport","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('response_field','response_field','response_field.json',192,192,[],
               'response_field probe_response_field probe_mapping skin_phase codec_prior pigment_delta probe_pigment_delta skin_isolation probe_skin_isolation probe_relay native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('pad_fittings','pad_fittings','pad_fittings.json',193,193,[],
               'pad_fittings probe_pad_fittings saddle mount probe_mount probe_relay exposure_cache production_batches wire_profile native_pass revision transport anchor complexion optical_series waterline trace_reflection regions',
               configs=["pad-fittings","nose-rest","mount","wire-profile","anchor","batches"],dependencies=nose_targets),
        family('return_wire','return_wire','return_wire.json',194,194,[],
               'return_wire probe_return_wire pad_fittings probe_pad_fittings saddle mount probe_mount probe_relay exposure_cache production_batches wire_profile native_pass revision transport anchor complexion optical_series waterline trace_reflection regions',
               configs=["return-wire","pad-fittings","nose-rest","mount","wire-profile","anchor","batches"],dependencies=nose_targets),
        family('falloff','falloff','falloff.json',195,195,[],
               'falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom',
               configs=["falloff","temporal-crop","shaft-flow","anchor"]),
        family('swept_hair','swept_hair','swept_hair.json',196,196,[],
               'swept_hair falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom',
               configs=["swept-hair","falloff","temporal-crop","shaft-flow","anchor"]),
        family('residual_polish','residual_polish','residual_polish.json',197,197,[],
               'residual_polish probe_residual_polish response_field probe_mapping skin_phase codec_prior pigment_delta probe_pigment_delta skin_isolation probe_skin_isolation probe_relay native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["residual-polish","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('lid_pigment','lid_pigment','lid_pigment.json',198,198,[],
               'lid_pigment probe_lid_pigment response_field probe_mapping skin_phase codec_prior pigment_delta probe_pigment_delta skin_isolation probe_skin_isolation probe_relay native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["lid-pigment","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('lid_film','lid_film','lid_film.json',199,199,[],
               'lid_film probe_lid_film lid_pigment probe_pigment_delta probe_skin_transport probe_spatial skin_transport probe_relay pigment_delta response_field probe_mapping skin_phase codec_prior skin_isolation probe_skin_isolation native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["lid-film","lid-pigment","skin-transport","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('fold_response','fold_response','fold_response.json',200,200,[],
               'fold_response probe_fold_response lid_film probe_lid_film lid_pigment probe_pigment_delta probe_skin_transport probe_spatial skin_transport probe_relay pigment_delta response_field probe_mapping skin_phase codec_prior skin_isolation probe_skin_isolation native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["fold-response","lid-film","lid-pigment","skin-transport","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('temporal_transport','temporal_transport','temporal_transport.json',201,201,[],
               'temporal_transport probe_temporal_transport hair_profile probe_hair_profile falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom publish studio studio_sweep render',
               configs=["temporal-transport","falloff","temporal-crop","shaft-flow","anchor","studio","polish"]),
        family('glimmer','glimmer','glimmer.json',202,202,[],
               'glimmer probe_glimmer reflected_eye probe_reflected_eye emitter_balance probe_emitter_balance incident_layers irradiance lash_arc transport relay probe_relay exposure_cache native_pass pantoscopic standoff probe_standoff ocular_strips aperture_colour shadow_profiles spectacle_shadow mount probe_mount probe_glass wire_profile direct_balance complexion revision optical_series waterline camera regions anchor trace_reflection production_batches',
               configs=["glimmer","reflected-eye","emitter-balance","emitter-guard","incident-layers","lash-arc","relay","relay-light","pantoscopic","standoff","ocular-strips","aperture-colour","spectacle-shadow","mount","wire-profile","anchor"]),
        family('lid_coherence','lid_coherence','lid_coherence.json',203,203,[],
               'lid_coherence probe_lid_coherence lid_film probe_lid_film lid_pigment probe_pigment_delta probe_skin_transport probe_spatial skin_transport probe_relay pigment_delta response_field probe_mapping skin_phase codec_prior skin_isolation probe_skin_isolation native_pass revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["lid-coherence","lid-film","lid-pigment","skin-transport","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('temple_light','temple_light','temple_light.json',204,204,[],
               'temple_light temporal_transport probe_temporal_transport hair_profile probe_hair_profile falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom publish studio studio_sweep render',
               configs=["temple-light","temple-fit","temporal-transport","falloff","temporal-crop","shaft-flow","anchor","studio","polish"]),
        family('lateral_skin','lateral_skin','lateral_skin.json',205,205,[],
               'lateral_skin probe_lateral_skin labial_light optical_series surface_response pigment_delta build_data palpebral release_maps mesh_audit revision polish complexion regions raster transport gloss feedback generate_textures render studio studio_sweep publish',
               configs=["lateral-skin","labial-light","studio","polish"]),
        family('hair_axes','hair_axes','hair_axes.json',206,206,[],
               'hair_axes temple_light temporal_transport probe_temporal_transport hair_profile probe_hair_profile falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series probe_series anchor camera regions complexion coverage transport gloss raster groom publish studio studio_sweep render',
               configs=["hair-axes","temple-light","temple-fit","temporal-transport","falloff","temporal-crop","shaft-flow","anchor","studio","polish"]),
        family('skin_gradient','skin_gradient','skin_gradient.json',207,207,[],
               'skin_gradient lateral_skin probe_lateral_skin labial_light optical_series surface_response pigment_delta build_data palpebral release_maps mesh_audit revision polish complexion regions raster transport gloss feedback generate_textures render studio studio_sweep publish',
               configs=["skin-gradient","lateral-skin","labial-light","studio","polish"]),
        family('scalp_partition','scalp_partition','scalp_partition.json',208,208,[],
               'scalp_partition probe_scalp_partition temple_light hair_profile temporal_transport falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series anchor camera regions complexion coverage transport gloss raster groom publish studio studio_sweep render pigment_delta build_data labial_light palpebral mesh_audit generate_textures surface_response feedback polish',
               configs=["scalp-partition","temple-light","temporal-transport","falloff","temporal-crop","shaft-flow","anchor","studio","polish"]),
        family('fold_balance','fold_balance','fold_balance.json',209,209,[],
               'fold_balance lid_coherence lid_film probe_lid_film lid_pigment probe_pigment_delta probe_skin_transport probe_spatial skin_transport probe_relay pigment_delta response_field probe_mapping skin_phase codec_prior skin_isolation probe_skin_isolation release_maps revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["fold-balance","lid-coherence","lid-film","lid-pigment","skin-transport","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('cheek_relief','cheek_relief','cheek_relief.json',210,210,[],
               'cheek_relief probe_cheek_relief grain_study macro_tilt microrelief skin_relief skin_phase codec_prior probe_pigment_delta probe_skin_transport skin_transport pigment_delta build_data palpebral release_maps revision exposure_cache optical_series production_batches waterline regions transport labial_light complexion generate_textures raster mesh_audit surface_response polish feedback plates publish studio studio_sweep render',
               configs=["cheek-relief","macro-relief","macro-tilt","grain-study","microrelief","mold","skin-phase","codec-prior","palpebral","studio","polish"]),
        family('temporal_spacing','temporal_spacing','temporal_spacing.json',211,211,[],
               'temporal_spacing scalp_partition probe_scalp_partition temple_light strand_bundle hair_profile temporal_transport falloff temporal_crop shaft_flow lash_fit revision sideburn optical_series anchor camera regions complexion coverage transport gloss raster groom publish studio studio_sweep render pigment_delta build_data labial_light palpebral mesh_audit generate_textures surface_response feedback polish',
               configs=["temporal-spacing","scalp-partition","temple-light","temporal-transport","falloff","temporal-crop","shaft-flow","anchor","studio","polish"]),
        family('fold_band','fold_band','fold_band.json',212,212,[],
               'fold_band fold_balance lid_coherence lid_film probe_lid_film lid_pigment probe_pigment_delta probe_skin_transport probe_spatial skin_transport probe_relay pigment_delta response_field probe_mapping skin_phase codec_prior skin_isolation probe_skin_isolation release_maps revision exposure_cache optical_series production_batches waterline ray_map regions transport labial_light palpebral complexion microrelief generate_textures raster mesh_audit lid_continuity',
               configs=["fold-band","fold-balance","lid-coherence","lid-film","lid-pigment","skin-transport","response-field","skin-phase","codec-prior","skin-isolation","ray-map","lid-continuity","palpebral","microrelief"]),
        family('wire_finish','wire_finish','wire_finish.json',213,213,[],
               'wire_finish probe_wire_finish wire_profile probe_relay bevel native_pass revision optical_series production_batches waterline regions transport complexion raster pigment_delta exposure_cache feedback polish',
               configs=["wire-finish","wire-profile","polish"]),
        family('relief_guard','relief_guard','relief_guard.json',214,214,[],
               'relief_guard cheek_relief probe_cheek_relief grain_study macro_tilt microrelief skin_relief skin_phase codec_prior probe_pigment_delta probe_skin_transport skin_transport pigment_delta build_data palpebral release_maps revision exposure_cache optical_series production_batches waterline regions transport labial_light complexion generate_textures raster mesh_audit surface_response polish feedback plates publish studio studio_sweep render',
               configs=["relief-guard","cheek-relief","macro-relief","macro-tilt","grain-study","microrelief","mold","skin-phase","codec-prior","palpebral","studio","polish"]),
        family('alloy_response','alloy_response','alloy_response.json',215,215,[],
               'alloy_response probe_alloy_response wire_finish probe_wire_finish wire_profile probe_relay bevel native_pass revision optical_series production_batches waterline regions transport complexion raster pigment_delta exposure_cache feedback polish',
               configs=["alloy-response","wire-finish","wire-profile","polish"]),
        curved_trim_stage(),chin_variant.stage(),root_pigment.stage(),secondary_fibres.stage(),
        vestibule.stage(),nested_turn.stage(),temple_taper.stage(),temple_grade.stage(),temple_blend.stage(),
        canthal_transfer.stage(),selection_stage(),scale_stage()]


def plan():
    from .studio_delivery import stages as delivery_stages
    from .analyze_photos import discover
    sources=discover()
    if not sources:
        raise RuntimeError('No photos available in assets/')
    metadata=sorted((ROOT/'configs/annotations').glob('*.json'))
    host=os.uname()
    stages=[
        step('environment',lambda:python('check','check_environment'),host_check,
             lambda:[REPORT/'environment.json',*REPORT.glob('cycles-*.png')],
             'common check_environment runtime bootstrap',['device'],[ROOT/'requirements.lock'],
             dict(target=os.getenv('PORTRAIT_DEVICE','auto'),python=sys.version,
                  torch_python=os.getenv('PORTRAIT_TORCH_PYTHON'),platform=host.machine,
                  kernel=host.release,blender=str(BLENDER),user_site=os.getenv('PYTHONNOUSERSITE'))),
        step('photos',lambda:python('photos','analyze_photos'),photo_check,
             lambda:[CP/'photos',REPORT/'photos.json',REPORT/'photo_analysis.md',*REPORT.glob('landmarks_*.png')],
             'analyze_photos',['analysis'],sources+metadata),
        geometry('fit','01_pca','reconstruct_face'),
        geometry('contour','02_contour','optimize_geometry',['contour']),
        geometry('relief','03_relief','optimize_geometry',['relief']),
        step('surfaces',lambda:blender('surfaces','surfaces'),surfaces_check,
             lambda:[CP/'04_surface'],'surfaces scene',['sculpt']),
        step('skin',material,material_check,lambda:[CP/'05_skin',CP/'04_surface/sculpt_mm.npy',
             REPORT/'skin.json',*skin_maps()],'generate_textures bake build_skin_material regions',['textures','seed']),
        step('features',features,feature_check,lambda:[CP/'06_features',*feature_maps()],
             'feature_proof features build_eyes build_mouth build_glasses',['seed']),
        step('groom',lambda:python('groom','groom'),groom_check,lambda:[CP/'07_groom'],
             'groom build_hair',['groom','seed'])]
    from . import exchange_delivery,orbit_continuity,rear_release,view_transfer
    delivery=map(rear_release.extend,delivery_stages())
    return stages+feedback_stages()+[view_transfer.extend(orbit_continuity.extend(exchange_delivery.extend(stage)))
                                     for stage in delivery]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--to',help='Last stage to run, inclusive')
    parser.add_argument('--from',dest='restart',help='Archive and rerun beginning at this stage')
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    if args.offline:
        os.environ['PORTRAIT_OFFLINE']='1'
    stages=plan()
    if args.list:
        print(' '.join(s.label for s in stages))
        return
    with (CP/'.workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        python('prepare','bootstrap')
        run(stages,to=args.to,restart=args.restart)


if __name__=='__main__':
    main()
