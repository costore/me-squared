"""Calibrate a fixed rear bounce in the actual studio and audit both packed documents."""
from dataclasses import replace
from .common import ROOT,TEX,OUT,read,write,digest
from .assembly import EDIT,SCENES,headless
from . import rear_fill


def link(work,key):
    original=work/'primary'
    report=work/'rear/decision.json'
    row=read(original/(key+'.json'))
    study=read(report)
    src=original/SCENES[key]
    if (row['file']!=src.name or row['sha']!=digest(src) or row['version']!=study['profile']
            or study['source']!=digest(original/EDIT)):
        raise ValueError('Rear light was evaluated on a different subject')
    return dict(parent=row['sha'],decision=digest(report),choice=study['chosen'],
             installer=digest(ROOT/'scripts/probe_rear_release.py'),
             objects=row['objects']+int(study['chosen'] is not None)
                     +int('nape' in (study['chosen'] or {})))


def publish_one(work,key,maps,render):
    from .neutral_publish import copy_checked
    original=work/'primary'
    raw=work/'source'
    report=work/'rear/decision.json'
    stamp=link(work,key)
    src=original/SCENES[key]
    dst=raw/src.name
    info=read(original/(key+'.json'))
    record=raw/(key+'.json')
    log=raw/(key+'.check.log')
    if digest(maps)!=info['origin']['material']:
        raise ValueError('Unexpected material on rear light test')
    missing=not record.is_file()
    if render and missing:
        raw.mkdir(exist_ok=True,parents=True)
        if stamp['choice'] is None:
            copy_checked(src,dst,stamp['parent'])
        else:
            headless('install rear '+key,src,['scripts/probe_rear_release.py'],
                      raw/(key+'.build.log'),[report,dst,stamp['parent']])
        headless('verify rear '+key,dst,['tests/blender_asset.py','tests/blender_publication_maps.py',
                      'tests/blender_rear.py'],log,[maps,report])
    checksum=digest(dst)
    checks=[s for s in log.read_text().splitlines()
               if s.startswith(('ASSET_OK ','MATERIAL_OK ','PANEL_OK '))]
    expected=f"PANEL_OK {stamp['decision']} {stamp['objects']} {checksum}"
    if (len(checks)!=3 or checks[-1]!=expected or not checks[0].startswith('ASSET_OK ')
            or checks[1]!=info['verified'][1] or (stamp['choice'] is None)!=(checksum==stamp['parent'])):
        raise ValueError('Unverified or mismatched panel installation '+key)
    proof=dict(info,sha=checksum,rear=stamp,objects=stamp['objects'],verified=checks)
    if render and missing:
        write(record,proof)
    if read(record)!=proof:
        raise ValueError('Recording does not match the rear-light proof '+key)
    return proof


def prepare(folder,choice,maps,work):
    from .softbox_release import prepare as establish_light
    establish_light(folder,choice,maps,work)
    rear_fill.study(work/'primary'/EDIT,work/'rear',folder,True)
    for key in SCENES:
        publish_one(work,key,maps,True)


def audit(folder,work,maps,output=OUT):
    proof=rear_fill.study(work/'primary'/EDIT,work/'rear',folder,False)
    for key in SCENES:
        source=publish_one(work,key,maps,False)
        row=read(output/(key+'.json'))
        if (row['rear']!=source['rear'] or row['origin']!=source['origin']
            or (row['sha'] if key=='sculpt' else row['neutral']['root'])!=source['sha']):
            raise ValueError('Unregistered panel published on '+key)
    return dict(lamp=proof['chosen'],measures=proof.get('pair'),record=digest(work/'rear/decision.json'))


def round_trip(work,output,build=False):
    """Re-open exactly what the user receives, after the rest-pose binding."""
    from .neutral_publish import DOCUMENT
    rear=work/'rear/decision.json'
    emitter=work/'emitter/decision.json'
    checks={}
    for key,name in dict(SCENES,rest='neutral/'+DOCUMENT).items():
        row=read(output/(('edit' if key=='rest' else key)+'.json'))
        target=output/name
        checksum=row['neutral']['document'] if key=='rest' else row['sha']
        if (digest(target)!=checksum or row['rear']['decision']!=digest(rear) or
                row['emitter']['decision']!=digest(emitter)):
            raise ValueError('Final studio file or light decision changed '+key)
        log=work/'luminaires'/(key+'.log')
        count=row['objects']
        expected=[f'PANEL_OK {digest(rear)} {count} {checksum}',
                  f'EMITTER_OK {digest(emitter)} {count} {checksum}']
        if row.get('camera_response'):
            optic=row['camera_response']
            calibration=optic['effective']
            expected.append(f"RESPONSE_OK {row['version']} {calibration['gamma']} {calibration['exposure']} {optic['source']}")
        def lines():
            if not log.is_file():
                return []
            return [v for v in log.read_text().splitlines() if v.startswith(('PANEL_OK ','EMITTER_OK ','RESPONSE_OK '))]
        if build and lines()!=expected:
            log.parent.mkdir(parents=True,exist_ok=True)
            headless('reopen final lights '+key,target,
                     ['tests/blender_rear.py','tests/blender_emitter.py']+
                     (['tests/blender_response.py'] if row.get('camera_response') else []),log,[key,rear,emitter])
        if lines()!=expected:
            raise ValueError('Unverified studio lighting after publication '+key)
        checks[key]=dict(objects=count,sha=checksum,proof=digest(log))
    return checks


def finish(stage):
    from .neutral_publish import WORK
    stage.action()
    round_trip(WORK,OUT,True)


def inspect(stage):
    from .neutral_publish import WORK
    from .assembly import current
    paths,summary=stage.validate()
    from .delivery import STUDIO
    from .softbox_release import verify
    summary['eye_source']=verify(current(),STUDIO/'focus/selected.json',TEX/'final/manifest.json',WORK,OUT)
    summary['rear_light']=audit(current(),WORK,TEX/'final/manifest.json')
    summary['lighting_proofs']=round_trip(WORK,OUT)
    return paths,summary


def extend(stage):
    if stage.label=='report':
        return replace(stage,files=stage.files+[ROOT/'scripts/emitter_review.py'])
    if stage.label!='assembly':
        return stage
    extra=[ROOT/'scripts'/(x+'.py') for x in
             'rear_release rear_fill probe_rear_fill probe_rear_release studio_quality lens_edge exchange_meter pixel_audit production_batches'.split()]
    extra+=[ROOT/'configs'/(x+'.json') for x in
                  ['rear-fill','studio-quality','lens-edge','exchange-meter','pixel-audit']]
    extra+=[ROOT/'scripts'/(x+'.py') for x in
              'eye_source probe_eye_source softbox_release probe_softbox_release glare portraits'.split()]
    extra.extend([ROOT/'scripts/response_sync.py',ROOT/'scripts/probe_response_sync.py',ROOT/'tests/blender_response.py'])
    extra.extend([ROOT/'configs/eye-source.json',ROOT/'tests/blender_emitter.py',ROOT/'tests/blender_rear.py'])
    return replace(stage,files=stage.files+extra,action=lambda:finish(stage),validate=lambda:inspect(stage))
