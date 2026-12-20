"""Self-contained local review of native vs real imported GLB shots and their measurements."""
from pathlib import Path
import json,os
from urllib.parse import quote
import numpy as np
from .common import ROOT,read,digest
from .exchange_meter import score,SET

TEMPLATE=ROOT/'scripts/exchange.html'
LABELS={'eye_R':'右眼','eye_L':'左眼','periocular':'眼周','brows':'眉毛','hair':'头发',
        'beard':'胡须','skin':'皮肤','lips':'嘴唇','glasses':'镜架及邻域'}
NAMES={'trial-1':'初次导出','tissue':'组织色与透光','wet':'角膜折射','sun':'毛发亮度',
       'film':'反射与毛干','glaze':'透明涂层','filament_wet':'逐根着色与折射','filament_film':'逐根着色与涂层',
       'issued':'发布文件复验'}


def link(item,base):
    return quote(os.path.relpath(item,base).replace(os.sep,'/'),safe='/.-_')


def embed(obj):
    return json.dumps(obj,allow_nan=False,ensure_ascii=False,separators=(',',':')).replace(
            '<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')


def metrics(record):
    rows=[]
    for key,label in LABELS.items():
        zone=record['regions'].get(key)
        if zone is None:
            continue
        rows.append(dict(name=label,error=255.*zone['mae'],difference=float(np.mean(zone['bias_rgb'])*255.),
            detail=zone['imported_detail']/max(1.e-7,zone['expected_detail']),de=zone['delta_e']))
    return rows


def collect(item,key,base):
    data=read(item/'regional.json')
    request=read(item/'request.json')
    pair=read(item/'comparison.json')
    if data['request']!=digest(item/'request.json') or data['proof']!=digest(item/'comparison.json'):
        raise ValueError('Changed experimental receipt')
    def path(p):
        return link(p,base)
    title=NAMES.get(key,key)
    if key.startswith('tuned_'):
        title='自动校色 · '+key.split('_')[1]
    shots={}
    for photo,row in pair['difference'].items():
        shots[photo]=dict(size=row['size'],mae=255.*row['mae'],tail=255.*row['p95'],
            files=[path(item/k/(photo+'.png')) for k in ('native','imported')])
    profile=item/'changes.json'
    return dict(name=title,hash=pair['proof']['sha256'][:12],score=score(data,SET)['total'],
        panels=shots,metrics=metrics(data),photo=data['versions'],reflection=data['glint'],
        proof=path(item/'regional.json'),parameters=path(profile) if profile.is_file() else None,
        blend=path(item/'roundtrip.blend') if (item/'snapshot.json').is_file() else None,
        glb=path(Path(request['glb'])),samples=request['settings']['samples'],
        mesh=pair['proof']['meshes'],maps=pair['proof']['images'])


def render(data):
    template=TEMPLATE.read_text()
    if template.count('%%DATA%%')!=1:
        raise ValueError('Expected one data block')
    return template.replace('%%DATA%%',embed(data))


def html(work,page,source,glb):
    selected=read(work/'ranking.json')
    issued=read(work/'issued.json')
    keys=list(selected['profiles'])
    if issued['proof'] not in keys:
        keys.append(issued['proof'])
    rows={k:collect(work/k,k,page) for k in keys}
    for k in selected['profiles']:
        rows[k]['issues']=selected['trials'][k]['issues']
    return render(dict(rows=rows,choice=issued['proof'],winner=selected['best'],final=True,
             scene=link(source,page),model=link(glb,page),audit=link(work/'ranking.json',page)))


def save(work,page,source,glb):
    page.mkdir(exist_ok=True,parents=True)
    (page/'index.html').write_text(html(work,page,source,glb),encoding='utf-8')


def pilot(work,page,keys):
    page.mkdir(exist_ok=True,parents=True)
    rows={key:collect(work/key,key,page) for key in keys}
    initial=read(work/keys[0]/'request.json')
    if len({read(work/key/'request.json')['hashes']['native'] for key in keys})!=1:
        raise ValueError('Mismatched pilot inputs')
    best=min(rows,key=lambda k:rows[k]['score'])
    payload=dict(rows=rows,choice=best,winner=best,final=False,scene=link(initial['source'],page),
                 model=rows[best]['glb'],audit=rows[best]['proof'])
    (page/'index.html').write_text(render(payload),encoding='utf-8')
    return best
