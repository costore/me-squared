"""Local index of the actual depth-of-field tests. No image resynthesis or network requests."""
from html import escape
import math
import os
from urllib.parse import quote
from .common import digest,read


def link(base,target):
    return quote(os.path.relpath(target,base),safe='/-.')


def picture(base,path,label):
    if read(path.with_suffix('.json')).get('sha')!=digest(path):
        raise ValueError('Changed sensor exposure')
    url=link(base,path)
    caption=escape(label)
    return (f'<figure><a href="{url}" target="_blank" rel="noopener">'
        f'<img src="{url}" alt="{caption}" loading="lazy"></a><figcaption>{caption}</figcaption></figure>')


def change(a,b):
    if not 0.<a<math.inf or not 0.<=b<math.inf:
        raise ValueError('Invalid optical loss')
    delta=(b/a-1.)*100
    if abs(delta)<.05:
        return '<span>持平</span>'
    tag='better' if delta<0 else 'worse'
    return f'<span class="{tag}">{"下降" if delta<0 else "上升"} {abs(delta):.1f}%</span>'


def page(name,sections):
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; connect-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>微距镜头 · 对焦复核</title>
<style>
:root{color-scheme:dark;font:16px/1.7 system-ui,'Noto Sans CJK SC',sans-serif;background:#141615;color:#f0f1eb;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}body{margin:0 auto;width:min(92vw,1100px);padding-bottom:6rem}
header,article h3,summary,.row{display:flex;align-items:center;justify-content:space-between;gap:.5rem;flex-wrap:wrap}
header{padding:1.2rem 0;border-bottom:1px solid #353936;color:#afb4b1;font-size:.9rem}
header span{color:#b9e9d7;max-width:100%;overflow-wrap:anywhere}
h1{font-size:clamp(2rem,4.5vw,3.25rem);letter-spacing:.01em;margin:2rem 0 .2rem}
h2{font-size:1.7rem;margin:0}h3{font-size:1.04rem;margin:.8rem 0}
em{font-style:normal;font-size:.82rem;letter-spacing:.09em;color:#a7e1cc}
p{max-width:53em;margin:.6em 0;color:#ced0cb}
a{color:#b9e9d7;text-underline-offset:4px}
section{border-top:1px solid #353936;margin-top:2.4rem;padding-top:1.9rem}
article{padding:.7rem 0 1rem}article+article{border-top:1px solid #353936}
small,figcaption{font-size:.87rem;font-weight:400;color:#b7bdb9}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin:1rem 0 0}
figure{margin:0}img{display:block;width:100%;border-radius:7px;object-fit:contain}
figcaption{padding:.4rem 0 .15rem}a img:hover{outline:2px solid #b9e9d7}
.better{color:#b9e9d7}.worse{color:#efbe8e}
details{padding:.15rem 0 .35rem}summary{font-size:.88rem;color:#b9e9d7;cursor:pointer;justify-content:start}
summary:before{content:'＋'}details[open] summary:before{content:'−'}
@media(max-width:650px){:root{font-size:14px}.pair{gap:.5rem}.row{align-items:baseline}article h3{gap:.1rem}figure img{border-radius:4px}}
</style></head><body><header><b>人像复核 / 微距</b><span>""" +escape(name)+"""</span></header>
<h1>哪些细节落在焦内</h1>
<p>用本机的 Cycles 渲染同一张脸。在每个取样位置，先关闭景深并更换随机种子两次，找出能重复出现的纹理。再打开景深，比较不同设置保留了多少纹理。</p>
<p>下方的数值是三个空间频段的加权误差，越小越接近关闭景深的对照。每组均保留误差上升的区域。相机、光源与材质对皮肤观感都有影响，这项测量无法验证本人实际的毛孔位置或深度。</p>
<small>点击图片打开原始 16 位 PNG。分区来自 4096 像素长边的成像平面，整幅构图预览另行标注。</small>
""" + ''.join(sections)+'</body></html>\n'


def pair(base,paths,labels):
    return '<div class="pair">'+''.join(picture(base,p,l) for p,l in zip(paths,labels,strict=True))+'</div>'


def section(tag,name,sub,accepted):
    status='采用候选设置' if accepted else '保留原设置'
    return f'<section><em>{escape(tag)}</em><div class="row"><h2>{name}</h2><span>{status}</span></div><p>{sub}</p>'


def aperture_label(name,item):
    return f"{name}　f/{item['f_stop']:g}　对焦 {item['focus_m']*1000:.1f} mm"


def crop(i,device,a,b,body):
    return (f'<article><h3>取样 {i+1:02d} <small>{device}　{a:.4f} → {b:.4f}</small>'
            +change(a,b)+'</h3>'+body+'</article>')


def orientation(base,lab,result):
    if 'before' not in result:
        if result.get('approved') is not False:
            raise ValueError('Incomplete optical evidence')
        return section('机位筛选','面颊转角','转角未能改善皮肤对焦范围，保留原机位。',False)+'</section>'
    mapped=read(lab/'mapped.json')
    if result['model']!=mapped['input'] or result['input']!=digest(lab/'mapped.json'):
        raise ValueError('Stale pose evidence')
    spec=mapped['result']
    sources=['incumbent','candidate']
    models=[spec[k] for k in sources]
    labels=[aperture_label(n,q) for n,q in zip(('原机位','候选机位'),models)]
    lens=spec['lens']
    yaw,pitch=models[1]['offset']
    coverage=[v['fraction_3px'] for v in models]
    intro=(f'镜头 {lens:g} mm，绕同一个面颊位置水平转动 {yaw:+g}°，仰角变化 {pitch:+g}°。'
           f'预计散焦直径低于 3 像素的采样点占比从 {coverage[0]:.1%} 变为 {coverage[1]:.1%}。'
           '两台相机对准同一批三维位置，视角会改变纹理的投影。各自对比本机位的关闭景深对照。'
           f'综合误差{change(1.,result["ratio"])}。')
    body=section('机位筛选','面颊转角',intro,result['approved'])
    body+=pair(base,[lab/'preview'/(k+'_test.png') for k in sources],
               ['构图预览 · '+v for v in labels])
    for i,(a,b) in enumerate(zip(result['before'],result['after'],strict=True)):
        path=lab/str(i)
        device=read(path/'complete.json')['device']
        if device not in ('CPU','GPU'):
            raise ValueError('Unknown optics device')
        display=pair(base,[path/(k+'_test.png') for k in sources],labels)
        display+='<details><summary>检查两台相机的无景深对照</summary>'
        for j in (1,2):
            display+=pair(base,[path/(k+f'_sharp{j}.png') for k in sources],
                          [p+f' · 随机采样 {j}' for p in ['原机位','候选机位']])
        body+=crop(i,device,a['loss'],b['loss'],display+'</details>')
    return body+'</section>'


def aperture(base,lab,view,record,opt):
    from .macro_focus import bracket
    row=record.get('aperture',record)
    plan=read(lab/'study.json')['focus'][view]
    title={'skin':'面颊微距','eye':'虹膜与眼睑'}[view]
    selected=row['option']
    trials=bracket(plan,opt[view].get('bracket',[]))
    if selected not in trials or trials[selected]!=row['fit']:
        raise ValueError('Unsupported focal setting')
    desc=(f'在原机位测试 {len(trials)} 组光圈与对焦距离。以下用误差最低的合格方案与原设置逐区对照，'
        '若全部未通过，则展示误差最低的未通过方案。'
        f'综合误差{change(1.,row["measured_ratio"])}。')
    if 'aperture' in record:
        desc+='最终面颊视图使用下方的转角方案，本节保留原机位的对焦过程。'
    body=section('光圈测试',title,desc,row['accepted'])
    settings=[aperture_label('原设置',plan['baseline']),aperture_label('候选',row['fit'])]
    for i,(a,b,device) in enumerate(zip(row['baseline'],row['candidate'],row['devices'],strict=True)):
        if device not in ('GPU','CPU'):
            raise ValueError('Unverified focus device')
        def file(kind):
            return lab/f'{view}-{i:02d}-{kind}.png'
        display=pair(base,[file('incumbent'),file(selected)],settings)
        display+='<details><summary>无景深对照与其余候选</summary>'
        display+=pair(base,[file('point1'),file('point2')],['随机采样 1','随机采样 2'])
        more=[t for t in trials if t!=selected]
        display+=pair(base,[file(k) for k in more],[aperture_label('候选',trials[k]) for k in more])
        body+=crop(i,device,a['loss'],b['loss'],display+'</details>')
    return body+'</section>'


def release(studio,base):
    from .macro_focus import resolve,OPT
    resolve(studio)
    folder=studio/'focus'
    selected=read(folder/'selected.json')
    rows=selected['results']
    parts=[aperture(base,folder,key,rows[key],OPT) for key in ('eye','skin')]
    path=folder/'orientation'
    parts.append(orientation(base,path,read(path/'assessment.json')))
    return page(selected['best']+' · 棚拍镜头复测',parts)
