"""One editable Blender head, shared by the inspected lighting setups and lenses."""
from .common import ROOT,CP,OUT,REPORT,read,write,digest
from .journal import signature

OPT=read(ROOT/'configs/portrait-folio.json')
WORK=CP/'rehearsal/folio'
PAGE=REPORT/'studies/folio'
DEST=OUT/'portfolio'


def matches(rows,rules,count):
    if not rows or set(rows)!=set(rules):
        raise ValueError('Different shot count')
    if len(set(v['camera'] for v in rows.values()))!=len(rows) or len(set(v['body'] for v in rows.values()))!=1:
        return False
    for key,rec in rows.items():
        rule=rules[key]
        if (rec['groups']!=OPT['subject'] or rec['glasses']!=rule['glasses'] or rec['frame']!=rule['frame']
            or rec['textures']!=count or rec['subject']!=OPT['objects'] or not rec['lights']
            or rec['visible']!=OPT['objects']-(0 if rule['glasses'] else OPT['frame_parts'])):
            return False
    return True


def verify(model,sha,plate,image):
    if digest(model)!=sha or digest(plate)!=image:
        raise ValueError('Model or plate changed in '+str(model))
    return dict(source=model.relative_to(ROOT).as_posix(),sha=sha,picture=plate.relative_to(ROOT).as_posix(),image=image)


def catalog(temple=None,eye=None,power=None):
    versions=REPORT/'studies'
    extras=OUT/'options'
    frame=read(REPORT/'standalone/spectacles/digital_human_spectacles.json')
    photo=read(OUT/'edit.json')
    if (photo['version']!=OPT['version'] or digest(OUT/'digital_human.blend')!=photo['sha']
        or frame['recipe']['original']!=photo['sha'] or frame['measurement']['parts']!=OPT['frame_parts']):
        raise ValueError('Different subject')
    body=verify(extras/'digital_human_spectacles.blend',frame['build']['sha256'],
           extras/'digital_human_spectacles.png',frame['render']['sha256'])
    sources={}
    def original(key):
        info=read(OUT/'renders'/(key+'.json'))
        if info['request']['source']!=photo['sha']:
            raise ValueError('Different release')
        return verify(OUT/'digital_human.blend',photo['sha'],OUT/'renders'/(key+'.png'),info['sha256'])
    for key in ('right90','skin','reference'):
        sources[key]=original(key)
    folder=extras/'portrait'
    for role in ['left','bare']:
        details=read(versions/'editorial'/(role+'.json'))['inputs']
        source=folder/('portrait_'+role)
        sources[role]=verify(source.with_suffix('.blend'),details['source'],
                source.with_suffix('.png'),details['frame']['sha256'])
    focus=read(versions/'diffusion/portrait.json')
    studio=read(versions/'front-reflection/proof.json')
    optic=read(versions/'iris-flash/limbus/proof.json')
    if not (focus['accept']['passes'] and studio['passed'] and optic['approved']):
        raise ValueError('Unregistered editorial alternative')
    sources['diffused']=verify(folder/'portrait_diffused.blend',focus['model'],
                folder/'portrait_diffused.png',focus['render']['sha256'])
    sources['front']=verify(extras/'studio/digital_human_studio.blend',studio['source'],
          extras/'studio/renders/front.png',read(extras/'studio/renders/front.json')['sha256'])
    corrections=dict(sclera=optic['profile'])
    def add(key,path,doc):
        plates=read(ROOT/doc['root']/'plates.json')
        if (not doc['approved'] or digest(ROOT/doc['root']/'plates.json')!=doc['plates']
             or doc['sha']!=plates['source']):
            raise ValueError('Missing or unconfirmed plate for '+key)
        sources[key]=verify(path,doc['sha'],path.parent/'renders'/(key+'.png'),plates['views'][key]['after'])
    if eye=='follicles':
        from .fibre_proofs import setup_contact
        label,model,doc,asset=setup_contact()
        reviewed=read(versions/'follicles/proof.json')
        add('eye',extras/'follicles/digital_human_eyelids.blend',reviewed)
        if label!=reviewed['label'] or asset['sha']!=reviewed['sha']:
            raise ValueError('Changed contact material')
        corrections['eyelash']=doc
    elif eye is None:
        add('eye',extras/'limbus/digital_human_limbus.blend',optic)
    else:
        raise ValueError('Unsupported eye profile')
    if temple:
        if temple=='temple':
            from .close_proof import hair_choice
            key,model,sha,data,folder=hair_choice()
            proof=read(versions/'temporal-rays/sensor/proof.json')
            path=extras/'temple/digital_human_temple.blend'
        elif temple=='direction':
            from .fibre_proofs import prepare_temples
            key,model,sha,folder,data=prepare_temples()
            proof=read(versions/'temporal-rays/direction/proof.json')
            path=extras/'direction/digital_human_groom.blend'
        else:
            raise ValueError('Unknown hairstyle')
        if proof['sha']!=sha or key!=proof['label']:
            raise ValueError('Changed hairstyle')
        add('right90',path,proof)
        corrections['hair']=dict(index=data['labels'].index(key),data=data)
    if power:
        proof=read(versions/'daylight/fixtures/proof.json')
        add('reference',extras/'fixtures/digital_human_lighting.blend',proof)
        corrections['lamp']=proof['lamps']
    return body,sources,corrections


def prepare(name,temple=None,eye=None,power=None):
    from .runtime import blender
    from .production_batches import on
    master,rigs,change=catalog(temple,eye,power)
    script=lambda k:digest(ROOT/'scripts'/(k+'.py'))
    deps=['probe_folio','probe_limbal_tint','probe_follicle_finish','shaft_flow','scene']
    plan=dict(label=name,version=OPT['version'],body=master,rigs=rigs,change=change,
        settings=OPT,workers={k:script(k) for k in deps})
    root=WORK/(name+'-'+signature(None,plan,[])[:16])
    doc=root/'assembly.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Conflicting collection')
    target=root/'portrait.blend'
    audit=root/'sealed.json'
    if not audit.exists():
        with on('CPU'):
            blender('Shared scene '+name,'probe_folio',doc,file=ROOT/master['source'],log=root/'assembly.log')
    receipt=read(audit)
    if (receipt['source']!=digest(doc) or receipt['asset']!=digest(target) or
         not matches(receipt['shots'],OPT['assignments'],receipt['textures'])):
        raise ValueError('Incomplete camera set')
    print('Shared portrait',target,receipt['textures'],'packed images',len(receipt['shots']),'scenes',flush=True)
    return root,plan,receipt
