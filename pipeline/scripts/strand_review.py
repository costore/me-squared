"""Offline comparison of archived physical groom trials. Preserve both local and global decisions."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import ROOT,digest,read,write
from .response_view import local_link

CFG=read(ROOT/'configs/strand-review.json')


def check_choice(record):
    names=record['order']
    count=len(set(record['probes']))
    if not count or count!=record['pairs'] or len(names)!=len(set(names)):
        raise ValueError('Repeated or missing camera measurements')
    chosen={}
    weight=record['sensor_weight']
    for key in names:
        row=record['relative'][key]
        data=np.array(row['per_probe'],'d')
        if data.shape!=(2,count) or not np.isfinite(data).all():
            raise ValueError('Missing original / full-scale samples')
        a,b=np.median(data,axis=1)
        change=float(a*weight+b*(1.-weight))
        if not np.allclose([a,b,change],[row['sensor'],row['plate'],row['delta']],atol=1.e-13,rtol=0):
            raise ValueError('Different unrounded median in the archive')
        chosen[key]=dict(wins=np.sum(data<0.,axis=1).tolist(),scores=data.tolist(),change=change,
                         medians=[float(a),float(b)])
    eps=record['settings']['equivalence']
    keep=[k for k in names if record['relative'][k]['eligible']]
    best=min(chosen[k]['change'] for k in keep)
    tie=[k for k in keep if chosen[k]['change']<=best+eps]
    if tie!=record['equivalent'] or tie[-1]!=record['best']:
        raise ValueError('Decision does not follow archived criterion')
    return dict(local=chosen,best=tie[-1],equivalent=tie,margin=eps,count=count)


def compare(scores,keys):
    if len(scores)!=2:
        raise ValueError('The measurement did not compare two scenes')
    out={}
    for k in ('held','fit'):
        out[k]={}
        for key in keys:
            a,b=[float(row[k][key]) for row in scores]
            if not np.isfinite(a+b):
                raise ValueError('Missing measured control')
            out[k][key]=dict(before=a,after=b,fraction=(b-a)/a if a else None)
    return out


def window(region,original,output):
    x,y,u,v=region
    w,h=original
    a,b=output
    if (not 0<=x<u<=w or not 0<=y<v<=h or min(a,b)<=0 or abs(a*h/b-w)>1.):
        raise ValueError('Different fields of view')
    return [round(x*a/w),round(y*b/h),round(u*a/w),round(v*b/h)]


def proof(path,out,sha=None):
    checksum=sha or digest(path)
    return dict(url=local_link(path,out,checksum),sha=checksum)


def full(folder,out):
    from .feedback import verify_round
    metrics=verify_round(folder)
    meta=read(folder/'prepared.json')
    if digest(folder/'prepared.json')!=read(folder/'scene.json')['source']:
        raise ValueError('Unlinked portrait scene')
    return dict(scene=proof(folder/'portrait.blend',out,meta['sha']),
          image=proof(folder/'matched.png',out),changes=proof(folder/'changes.json',out),
          report=proof(folder/'metrics.json',out),size=metrics['render_size'],
          identity=metrics['identity_cosine'],landmarks=metrics['render_landmarks']['mean_px'],
          colors={k:v['delta_e76'] for k,v in metrics['regions'].items() if k in ('beard','brows','skin','eyes')})


def archive(frame,out):
    from .response_sync import aligned
    origin=read(frame/'origin.json')
    doc=read(frame/'scene/edit.json')
    cert=read(frame/'assessment.json')
    meta=read(frame/'renders/reference.json')
    cfg=read(frame.parents[2]/'feedback'/frame.name/'params.json')['camera']
    if (origin['source']!=doc['sha'] or origin['capture']!=doc['origin']['parent']
          or meta['version']!=frame.name or doc['version']!=frame.name or cert['frame']!=meta['sha256']
          or not aligned(doc['camera_response'],cfg,meta)):
        raise ValueError('Unmatched original camera or tone response')
    return dict(scene=proof(frame/'scene/digital_human.blend',out,doc['sha']),
            image=proof(frame/'renders/reference.png',out,meta['sha256']),
            report=proof(frame/'metrics.json',out,cert['evaluation']),
            parent=origin['capture'],size=meta['resolution']),meta


def pair(folder,out,source,expected):
    from .optical_series import check
    from .pigment_delta import resized
    plan=read(folder/'plan.json')
    series=read(folder/'series.json')
    if (not check(folder,series) or len(series)!=2 or plan['model']!=source
        or plan['box']!=resized(plan['rect'],plan['original'],plan['resolution'])
        or digest(folder/'series.json')!=expected):
        raise ValueError('Incomplete corresponding exposures')
    return dict(series=proof(folder/'series.json',out,expected),settings=proof(folder/'plan.json',out),
        seed=plan['seed'],samples=plan['samples'],rect=plan['rect'],size=plan['resolution'],
        original=plan['original'],box=plan['box'],device=series[0]['device'],
        frames=[proof(folder/f'{i:03d}.png',out,row['sha']) for i,row in enumerate(series)])


def case(root,out,entry,records,metrics):
    name,module,area,title=entry
    folder=root/'feedback'/name
    lab=folder/'bench'
    step=read(folder/'changes.json')
    register=root/'feedback'/(module+'.json')
    roll=read(register)
    parent=step['parent']
    if (parent not in records or parent!=roll['initial'] or roll['skipped']
          or roll['best']!=(name if step['accepted'] else parent)):
        raise ValueError('Broken lineage '+name)
    before=records[parent]['scene']['sha']
    info=read(lab/'decision.json')
    if before!=info['source'] or not info['choice']:
        raise ValueError('No measured parent for '+name)
    keys=[k for k,_ in metrics[area]]
    series={}
    for stage in ('verification','large'):
        if 'proofs' in info:
            tag=info['proofs'][stage]
            values=info['scores'][stage]
            folder_id=stage
            combined=tag['series']
        else:
            tag=read(lab/(stage+'.json'))
            values=tag['measures']
            folder_id=tag['folder']
            combined=tag.get('series',tag.get('sha'))
        path=lab/folder_id
        if digest(path/'plan.json')!=tag['plan']:
            raise ValueError('Mismatched local calibration at '+name)
        load=pair(path,out,before,combined)
        series[stage]=dict(load,scores=compare(values,keys))
    check=series['large']
    native=series['verification']
    if (native['original']!=native['size'] or native['seed']==check['seed'] or
         check['rect']!=native['rect'] or check['original']!=native['size'] or max(check['size'])<4096):
        raise ValueError('Missing cross-scale test')
    series['native']=dict(size=records[name]['size'],rect=native['rect'],box=native['rect'],
         scores=compare(step['diagnostic']['frames'],keys),frames=[records[t]['image'] for t in (parent,name)])
    lights=[]
    if (lab/'relight.json').exists():
        record=read(lab/'relight.json')
        if not record['passed'] or digest(lab/'relight.json')!=step['updates']['edit']['relight']:
            raise ValueError('Changed lighting check')
        for i,row in enumerate(record['exposures']):
            spot=lab/'relit'/str(i)
            test=pair(spot,out,before,row['sha'])
            if read(spot/'plan.json')['lighting']!=row['lamps'] or not row['passed']:
                raise ValueError('Different lamps in reference')
            lights.append(dict(test,light=row['lamps'],contrast=row['texture_ratio'],delta=row['mean_delta']))
    return dict(id=name,parent=parent,title=title,area=area,accepted=step['accepted'],
               local=info['qualified'],option=info['choice'],decision=proof(lab/'decision.json',out),
               branch=proof(register,out),series=series,lights=lights)


def assemble(out,opt=CFG):
    from .analyze_photos import selected
    from .study_fork import locked
    out.mkdir(exist_ok=True,parents=True)
    src=ROOT/opt['archive']
    chosen=src/'rehearsal/selection'/opt['selection']/'choice.json'
    doc=read(chosen)
    roll=check_choice(doc)
    row=selected()[0]['row']
    image=proof(ROOT/row['file'],out,row['sha256'])
    first,last=opt['base'],opt['revision']
    records={key:full(src/'feedback'/key,out) for key in [first]+[v[0] for v in opt['cases']]}
    results=[case(src,out,entry,records,opt['metrics']) for entry in opt['cases']]
    plates={}
    frames=[]
    for key in (first,last):
        plates[key],meta=archive(src/'rehearsal/response'/key,out)
        if doc['scene_sha'][key]!=plates[key]['parent'] or plates[key]['parent']!=records[key]['scene']['sha']:
            raise ValueError('Released crop does not match trial')
        frames.append(meta)
        plates[key]['summary']={k:doc[k][key] for k in ('sensor','full_resolution')}
    if locked(frames)!=doc['locked']:
        raise ValueError('Different camera or sampling settings')
    return dict(photo=image,source_size=records[first]['size'],base=first,revision=last,
           controls=records,items=results,plates=plates,result=roll,choice=proof(chosen,out),
           areas=opt['roi'],labels=opt['metrics'])


def triptych(data,out):
    """An exact common crop at the source scale. Show RGB values without smoothing."""
    from .skin_comparison import typography
    from PIL import Image,ImageDraw
    from urllib.parse import unquote
    first,second=data['base'],data['revision']
    a,b,c,d=data['areas']['tuft']
    w,h=c-a,d-b
    panel=Image.new('RGB',(3*w+4*16,h+132),'#171b20')
    painter=ImageDraw.Draw(panel)
    chinese,font=typography()
    columns=[('原照' if chinese else 'Source',data['photo'])]
    for key in (first,second):
        columns.append((key.split('_')[0].upper(),data['controls'][key]['image']))
    for i,(name,frame) in enumerate(columns):
        path=out/unquote(frame['url'])
        if digest(path)!=frame['sha']:
            raise ValueError('Unverified triptych source')
        crop=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if list(crop.shape[1::-1])!=data['source_size'] or crop.shape[-1]!=3:
            raise ValueError('Nonmatching frame dimensions')
        crop=crop[b:d,a:c,::-1]
        if crop.dtype==np.uint16:
            crop=np.rint(crop.astype('d')/257.).astype('uint8')
        x=16+(16+w)*i
        panel.paste(Image.fromarray(crop), (x,52))
        painter.text((x,10),name,font=font(21),fill='#ebece8')
    y=52+h+13
    painter.text((16,y),'下唇与胡须   /   原照尺寸的同机位局部' if chinese else 'Source-scale detail  /  lower lip and beard',
                     font=font(18),fill='#b6ddcb')
    heading='两版均按原始像素裁取。棚拍与配对局部复测另见同目录的 index.html。' if chinese else 'Native pixels. For verification and studio comparisons, open index.html.'
    painter.text((16,y+29),heading,font=font(15),fill='#c0c7cb')
    panel.save(out/'underlip.png')


def publish(data,out):
    write(out/'readings.json',data)
    template=(ROOT/'scripts/strand_review.html').read_text(encoding='utf-8')
    if template.count('@@ARCHIVE@@')!=1:
        raise ValueError('Archive placeholder count')
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    (out/'index.html').write_text(template.replace('@@ARCHIVE@@',payload),encoding='utf-8')
    triptych(data,out)


def main():
    out=ROOT/'reports/studies/underlip'
    data=assemble(out)
    publish(data,out)
    print('Examined',len(data['items']),'and ranked',data['result']['best'],out)


if __name__=='__main__':
    main()
