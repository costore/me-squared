"""Verify and present the measured accessory studies and registration effects."""
import json,os
from pathlib import Path
from .common import ROOT,REPORT,digest,read,write,_plain
from . import registration_effect as reg,endpiece as ep
from .spectacle_contacts import review

OPT=read(ROOT/'configs/hardware-review.json')


def registration(data):
    def verify(entry):
        expected=reg.decompose(entry['matrix'])
        if any(expected[k]!=entry[k] for k in expected):
            raise ValueError('Impossible registration effect')
    fixed=data['fixed']
    verify(fixed)
    packet=dict(fixed=fixed)
    for label in ('standard','extra'):
        test=data['experiments'][label]
        for item in test['rows']:
            verify(item)
        minimum=data['configuration']['panels'][label]['minimum']
        summary=json.loads(json.dumps(reg.summarize(test['rows'],minimum),default=_plain))
        if test['summary']!=summary:
            raise ValueError('Inconsistent crop results')
        packet[label]=summary
    return packet


def gains(rows):
    if len(rows)!=2:
        raise ValueError('Improvement requires a pair')
    source,current=rows
    return {k:1.-ep.avg(current['profiles'],k)/ep.avg(source['profiles'],k)
            for k in ('fit','held','all')}


def ref(out,path,expected=None,root=ROOT):
    path=Path(path)
    if (not path.resolve().is_relative_to(root) or not path.is_file() or not path.stat().st_size):
        raise ValueError('Invalid evidence '+str(path))
    sha=digest(path)
    if expected and sha!=expected:
        raise ValueError('Changed image or registered file '+str(path))
    return {'file':os.path.relpath(path,out),'sha':sha}

def assembly(key,root,out,model):
    directory=REPORT/'studies/mount'/key
    file=directory/'connections.json'
    record=read(file)
    condition=read(root/'check.json')
    raw=read(root/'bvh.json')
    skin=read(root/'distances.json')
    source=record['source']
    if (source['parent']!=model['sha'] or condition['scene']!=model['sha']
         or source['measured']!=digest(root/'evaluated.npz') or raw['mesh']!=source['measured']
         or skin['mesh']!=raw['mesh'] or skin['inputs']!=digest(root/'check.json')
         or set(record['parts'])!=set(skin['surfaces']) or not record['closed']):
        raise ValueError('Unverified optical model')
    mapped=review([[*r['parts'],r['triangles']] for r in record['inspected']])
    if any(mapped[k]!=record[k] for k in mapped):
        raise ValueError('Changed geometry report')
    measurements=skin['surfaces']
    return dict(links=ref(out,file),clearance=ref(out,root/'distances.json'),parts=len(measurements),
        connected=mapped['contacts']-len(mapped['missing']),pairs=len(record['inspected']),
        violations=mapped['unintended'],missing=mapped['missing'],
        crossings=sum(i['crossings'] for i in measurements.values()),
        skin=min(r['min_gap_mm'] for r in measurements.values()),
        temple=[measurements['Temple.'+s]['min_gap_mm'] for s in 'RL'])


def camera_metrics(data):
    return dict(sface=data['identity_cosine'],px=data['render_landmarks']['mean_px'],loss=data['loss'],
                regions={key:data['regions'][key]['delta_e76'] for key in ('glasses','skin','head','eyes')})


def frames(name,cp,out,base):
    from .feedback import verify_round
    source=cp/'feedback'/name
    original=verify_round(source)
    prepared=read(source/'prepared.json')
    model=ref(out,source/'portrait.blend',prepared['sha'])
    native=dict(image=ref(out,source/'matched.png'),summary=camera_metrics(original),
                evidence=ref(out,source/'metrics.json'),comparison=ref(out,source/'comparison.png'))
    large=cp/'rehearsal/response'/name
    assessment=read(large/'assessment.json')
    if (read(large/'origin.json')['capture']!=model['sha'] or
        read(large/'scene/edit.json')['version']!=name):
        raise ValueError('Camera output does not belong to this model')
    plate=large/'renders/reference.png'
    record=read(plate.with_suffix('.json'))
    if record['sha256']!=assessment['frame'] or digest(plate.with_suffix('.json'))!=assessment['proof']:
        raise ValueError('Different scene or rendering settings')
    book=dict(image=ref(out,plate,assessment['frame']),summary=camera_metrics(read(large/'metrics.json')),
         evidence=ref(out,large/'metrics.json',assessment['evaluation']),
         comparison=ref(out,large/'comparison.png',assessment['visual']))
    hardware=REPORT/'studies/mount'/name if name==base else source/'hardware'
    return dict(key=name,model=model,native=native,plate=book,hardware=assembly(name,hardware,out,model),
                changes=ref(out,source/'changes.json'))


def compare(candidate,parent,reports,out,grid):
    evidence=reports/'registration'/(parent['key']+'__'+candidate['key'])/grid/'experiment.json'
    measured=read(evidence)
    conf=measured['configuration']
    for i,item in enumerate([parent,candidate]):
        if (item[grid]['image']['sha']!=conf['pixels'][i]['sha']
            or abs(measured['fixed']['matrix'][i][i]-item[grid]['summary']['sface'])>2.e-6):
            raise ValueError('Unverified camera measurements')
        data=conf['landmarks'][i]
        ref(out,ROOT/data['file'],data['sha'])
    return dict(source=ref(out,evidence),**registration(measured))


def checked_pair(folder,trial,controls):
    from .optical_series import check
    series=folder/'bench'/trial
    table=read(series/'series.json')
    plan=read(series/'plan.json')
    if (plan['model']!=digest(folder.parent/read(folder/'changes.json')['parent']/'portrait.blend')
           or not check(series,table) or len(table)!=len(controls)):
        raise ValueError('Unrelated image test')
    return table


def annotations(source,code,out):
    from .arm_profile import score
    from .analyze_photos import selected
    change=read(source/'changes.json')
    record=source/'bench/decision.json'
    calibration=read(record)
    if (digest(record)!=change['updates']['edit']['decision']
       or calibration['geometry']!=read(source/'prepared.json')['statistics']
       or calibration['source']!=digest(source.parent/change['parent']/'portrait.blend')):
        raise ValueError('Mismatched assembly')
    rod=code=='arm_profile'
    pairs={}
    view=selected()[0]
    for title,where in [('native','repeat' if rod else 'proof'),('plate','print')]:
        measured=calibration['panels' if rod else 'pairs'][where]
        table=checked_pair(source,where,measured)
        for i,row in enumerate(measured):
            shot=source/'bench'/where/f'{i:03d}.png'
            recheck=ep.readouts(view,shot)
            if row['profiles']!=recheck['profiles'] or row['bridge']!=recheck['bridge']:
                raise ValueError('Changed 2D observations')
        if table[-1]['geometry']!=calibration['geometry']:
            raise ValueError('Mismatched physical controls')
        values=gains([measured[0],measured[-1]])
        if rod:
            values['rods']={k:1-score(measured[-1],k)/score(measured[1],k)
                             for k in ('fit','held','all')}
        pairs[title]=values
    return dict(accepted=bool(change['accepted']),qualified=bool(calibration['qualified']),pairs=pairs,
                whole=bool(change['diagnostic']['local']),decision=ref(out,record))


def publish(out,config=OPT):
    from .analyze_photos import selected
    from .study_fork import locked
    if REPORT!=ROOT/'reports':
        raise ValueError('Publish inside the primary local reports tree')
    run=ROOT/config['branch']
    if not run.resolve().is_relative_to(ROOT/'checkpoints/rehearsal'):
        raise ValueError('Unregistered study')
    cp=run/'checkpoints'
    base=config['base']
    view=selected()[0]['row']
    photograph=ref(out,ROOT/view['file'],view['sha256'])
    parent=frames(base,cp,out,base)
    versions=[]
    for name,selector,label,notes in config['experiments']:
        item=frames(name,cp,out,base)
        detail=annotations(cp/'feedback'/name,selector,out)
        branch=read(cp/'feedback'/(selector+'.json'))
        if (branch['initial']!=base or branch['skipped']
             or branch['best']!=(name if detail['accepted'] else base)):
            raise ValueError('Changed approval conditions')
        item.update(label=label,notes=notes,**detail)
        item['registration']={grid:compare(item,parent,run/'reports',out,grid)
                              for grid in ('native','plate')}
        versions.append(item)
    settings=locked([read(cp/'rehearsal/response'/v['key']/'renders/reference.json')
                     for v in [parent,*versions]])
    doc=dict(base=parent,photo=photograph,variants=versions,views=config['sides'],camera=settings)
    write(out/'records.json',doc)
    page=(ROOT/'scripts/hardware_review.html').read_text()
    block=json.dumps(doc,default=_plain,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    (out/'index.html').write_text(page.replace('__MEASUREMENTS__',block),encoding='utf-8')


if __name__=='__main__':
    publish(REPORT/'studies/endpiece')
