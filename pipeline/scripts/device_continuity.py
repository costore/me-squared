"""Check mixed CPU/GPU joins at delivery resolution and screen archived photographic exposures."""
from collections import Counter
import struct
import cv2 as cv
import numpy as np
from .common import ROOT,CP,OUT,REPORT,digest,read,write,CONFIG
from . import orbit_continuity as motion,pixel_audit,region_pairs

OPT=read(ROOT/'configs/device-continuity.json')
PAGE=REPORT/'studies/region-pairs'


def boundary(states):
    if len(states)<4 or any(name not in ['CPU','GPU'] for name in states):
        raise ValueError('Unknown device')
    return [i for i,x in enumerate(states) if x!=states[i-1]]


def around(n,centers,radius):
    return sorted({(i+k)%n for i in centers for k in range(-radius,radius)})


def hue(a,b,c):
    if any(x.shape!=(3,) or not np.isfinite(x).all() for x in [a,b,c]):
        raise ValueError('Invalid RGB samples')
    residual=b-(a+c)*.5
    chroma=float(np.ptp(residual))
    diffuse=float(np.abs(residual).max())
    return dict(channels=residual.tolist(),color=chroma,excursion=diffuse,
        ok=chroma<=OPT['max_chroma_steps'] and diffuse<=OPT['max_channel_steps'])


def sensor(path):
    with path.open('rb') as f:
        header=f.read(26)
    return (len(header)==26 and header[:8]==b'\x89PNG\r\n\x1a\n' and header[25]==2
            and min(struct.unpack('>II',header[16:24]))>32)


def plates():
    frames=[row['view'] for row in read(ROOT/'configs/delivery.json')['stills']]
    measurements={}
    for k in frames:
        doc=PAGE/(k+'.json')
        v=read(doc)
        src=OUT/'renders'/(k+'.png')
        if (v['image']!=digest(src) or v['receipt']!=digest(src.with_suffix('.json'))
           or not v['passed'] or not v['chroma']['ok'] or v['checks']!=region_pairs.OPT):
            raise ValueError('Stale still or failed delivery measurement')
        rows=v['edges']
        peaks={a:max(q[a] for q in rows) for a in v['checks'] if a!='blur_pixels'}
        if (any(val>v['checks'][key] for key,val in peaks.items())
            or sum(int(q['mixed']) for q in rows)!=v['mixed']):
            raise ValueError('Seam report mismatch')
        measurements[k]=dict(pairs=len(rows),mixed=v['mixed'],hash=digest(doc),peaks=peaks)
    count=sum(row['pairs'] for row in measurements.values())
    mixed=sum(row['mixed'] for row in measurements.values())
    text=['# 分块渲染的重复采样检查','',
       f'{len(frames)} 幅静帧中检查了 {count} 处相邻区域，其中 {mixed} 处跨越 CPU 和 GPU。使用拼合前两块都实际渲染过的部分，每侧去掉靠近降噪边界的四分之一。表中列出每幅图各项最高值，峰值可能属于不同区域。','',
       '| 机位 | 交界 | 跨设备 | RGB 平均绝对差 | 最大通道偏差 | 平均 ΔE76 | 平滑后 ΔE76 第 95 百分位 |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for k,v in measurements.items():
        p=v['peaks']
        text.append(f"| [{k}]({k}.json) | {v['pairs']} | {v['mixed']} | {p['mae']:.3f} | "
          f"{p['max_channel_bias']:.3f} | {p['lab_mean']:.3f} | {p['lab_smoothed_p95']:.3f} |")
    text.extend(['','原始输入为 16 位每通道。RGB 差换算到 0 至 255。ΔE76 在 CIELAB 空间计算。统计量用于发现设备差异、裁切边界与降噪异常，不能验证人物的皮肤颜色或网格精度。','',
       '[阈值](../../../configs/region-pairs.json) · [原始文件与测量索引](plates.json)'])
    (PAGE/'stills.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    write(PAGE/'plates.json',dict(count=count,mixed=mixed,views=measurements))
    return count,mixed


def native():
    folder=CP/'15_orbit'
    n=CONFIG['render']['frames']
    device=[]
    frames=[]
    for i in range(n):
        path=folder/f'{i:04d}.png'
        q=read(path.with_suffix('.json'))
        if q['frame']!=i or q['count']!=n or q['sha256']!=digest(path):
            raise ValueError('Wrong sequence')
        device.append(q['device'])
        frames.append(path)
    cuts=boundary(device)
    centers=sorted(set(cuts)|{0})
    use=around(n,centers,OPT['radius'])
    settings=dict(motion.OPT,**OPT['native'])
    observed=motion.inspect(folder,n,use,settings)
    colors={}
    for i in use:
        img=cv.imread(str(frames[i]),cv.IMREAD_UNCHANGED)
        if img.dtype!=np.uint8 or img.shape[:2]!=(settings['height'],1920):
            raise ValueError('Bad frame format')
        border=round(img.shape[1]*(1.-OPT['central_width'])/2)
        colors[i]=np.array(cv.mean(img[:,border:-border])[:3][::-1])
    shifts={str(k):hue(colors[a],colors[k],colors[b]) for a,k,b in motion.triplets(n,use)}
    passed=observed['ok'] and all(v['ok'] for v in shifts.values())
    record=dict(cuts=cuts,total=n,devices=dict(Counter(device)),sequence=device,observed=observed,
            chroma=shifts,passed=passed,images={str(j):digest(frames[j]) for j in use})
    write(PAGE/'timeline.json',record)
    print(record['devices'],cuts,'windows',len(shifts),'ok',passed,flush=True)
    if not passed:
        raise ValueError('Investigate the original frames')
    return record


def archive():
    cv.setNumThreads(1)
    names=OPT['poses']
    eligible=lambda f:not any(k in f.name for k in OPT['exclude'])
    files=set((CP/'feedback').rglob('matched.png'))
    files|={p for p in (CP/'rehearsal').rglob('*.png') if p.stem in names}
    files|={p for p in OUT.rglob('*.png') if eligible(p)}
    files|=set((CP/'15_orbit').glob('????.png'))
    for key in OPT['additional_labs']:
        files|={p for p in (CP/'rehearsal'/key).rglob('*.png') if eligible(p)}
    target=PAGE/'independent.json'
    prev=read(target) if target.exists() else {}
    old=prev['images'] if prev.get('options')==pixel_audit.OPT else {}
    result={}
    fails=[]
    for i,p in enumerate(sorted(files)):
        if not sensor(p):
            continue
        k=str(p.relative_to(ROOT))
        sha=digest(p)
        v=old[k] if k in old and old[k]['sha']==sha else dict(pixel_audit.file(p),sha=sha)
        if not v['ok']:
            print('Inspect',k,flush=True)
            tag=p.with_name('color-failure.json')
            if not tag.is_file() or read(tag)['sha']!=sha:
                fails.append(k)
        result[k]=v
        if i%100==0:
            write(target,dict(options=pixel_audit.OPT,images={**old,**result},partial=True))
    record=dict(options=pixel_audit.OPT,selection=OPT,images=result,passed=sum(int(v['ok']) for v in result.values()),
         investigate=fails)
    print('Audited',len(result),'clear',record['passed'],'review',len(fails))
    write(target,record)
    if fails:
        raise ValueError('Unexpected chroma clusters '+str(fails))
    return record


if __name__=='__main__':
    print(plates())
    native()
    archive()
