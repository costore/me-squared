"""Publish the same unretouched Cycles exposure pair used to assess an iris highlight."""
from .common import read,digest,OUT,REPORT
from .eye_source import VIEWS


def recap(doc):
    if 'retest' not in doc:
        if doc['chosen'] is not None or doc['reason']=='confirmed':
            raise ValueError('Missing independent controls')
        return None
    used=doc['chosen'] is not None
    retest=doc['retest']
    earlier=doc['measurements']['repeat']['readings']
    shape,w,h=doc['settings']['lower'][doc['index']-1]
    if (used!=retest['passed'] or used!=(doc['reason']=='confirmed') or len(earlier)!=2
        or len(retest['measurements'])!=2 or set(retest['limits'])!=set(VIEWS)
        or (used and (not all(v['ok'] for v in retest['limits'].values())
           or doc['chosen']['shape']!=shape or doc['chosen']['power']!=doc['basis']['power']
           or [round(1000*t,6) for t in doc['chosen']['size']]!=[w,h]))):
        raise ValueError('The emitter in the portrait does not match the recorded trial')
    return dict(used=used,version=doc['version'],dimensions=[w,h],shape=shape,
          watts=doc['basis']['power'],original=[round(1000*f,1) for f in doc['basis']['size']],
          fraction=[k['fraction'] for k in earlier],aspect=[k['minor_major'] for k in earlier],
          peak=[k['eye']['peak'] for k in earlier],black=[k['eye']['near_black'] for k in earlier],
          limits=retest['limits'])


def validate(path,checksum,index,view,version,seed):
    receipt=path.with_suffix('.receipt')
    item=read(receipt)
    camera=path.with_suffix('.json')
    meta=read(camera)
    if (digest(receipt)!=checksum or digest(path)!=item['image'] or digest(camera)!=item['camera']
            or item['trial']['view']!=view or meta['version']!=version or item['index']!=index or item['seed']!=seed):
        raise ValueError('Unregistered emitter exposure')
    return meta


def gallery(lab,base,output,stamp,version,build=False):
    from .neutral_publish import copy_checked
    from .quality_report import relative,VIEWS as titles
    doc=lab/'decision.json'
    info=read(doc)
    if (info['version']!=version or stamp['decision']!=digest(doc) or stamp['lamp']!=info['chosen']
            or stamp['parent']!=info['source']):
        raise ValueError('An emitter exposure was not evaluated on this source')
    row=recap(info)
    if row is None:
        return None
    def link(source,name):
        sha=digest(source)
        dst=output/name
        if build:
            copy_checked(source,dst,sha)
        if digest(dst)!=sha:
            raise ValueError('Different image in the portrait gallery')
        return relative(base,dst)
    row['record']=link(doc,'measurements.json')
    row['views']=[]
    for group,views in [('repeat',('eye',)),('qualified',VIEWS)]:
        block=info['measurements'][group]
        folder=lab/block['folder']
        settings=info['settings']['repeat' if group=='repeat' else 'proof']
        if len(block['receipts'])!=len(views)*2 or not folder.resolve().is_relative_to(lab.resolve()):
            raise ValueError('Missing emitter comparison')
        for j,key in enumerate(views):
            tag='iris' if group=='repeat' else key
            pair=dict(key=tag,title='虹膜' if tag=='iris' else titles[key])
            for index,side in enumerate(('before','after')):
                k=2*j+index
                src=folder/f'{k:03d}.png'
                meta=validate(src,block['receipts'][k],k,key,version,settings['seed'])
                pair[side]=link(src,f'{tag}-{side}.png')
                for field in ('resolution','samples','device'):
                    if pair.setdefault(field,meta[field])!=meta[field]:
                        raise ValueError('Different exposure settings')
            row['views'].append(pair)
    return row


def final(build=False):
    from .neutral_publish import WORK
    from .quality_report import FINAL
    src=read(OUT/'edit.json')
    return gallery(WORK/'emitter',REPORT,FINAL/'emitter',src['emitter'],src['version'],build)


def notes(row):
    if not row:
        return ['','### 眼部灯光','', '本次未选出可做完整成对曝光的灯面。棚拍沿用原布光。','']
    action='保留了试验灯面' if row['used'] else '保留了原灯面'
    kind='椭圆' if row['shape']=='ELLIPSE' else '矩形'
    size=' × '.join(map(str,row['dimensions']))
    a,b=row['fraction']
    c,d=row['peak']
    return ['','### 眼部灯光','',f"下方柔光箱保持功率 {row['watts']:.4f} W、位置和颜色，测试了 {size} mm {kind}灯面。"
        f"独立曝光中，主高光占可见虹膜的比例由 {a:.2%} 变为 {b:.2%}，高分位亮度由 {c:.3f} 变为 {d:.3f}。"
        f"比较 8 个机位和摘镜对照后，{action}。这是棚拍选择，对原照场景无效。"
        '[同机位检查](index.html#emitterView) · [原始测量](final/emitter/measurements.json)','']
