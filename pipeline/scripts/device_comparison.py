"""Compare the actual CPU-only run through depth against the same early steps with HIP."""
from pathlib import Path
import os
import numpy as np
from .common import ROOT,REPORT,read,write,digest
from .journal import Journal


def compare_depth(a,b):
    if a.ndim!=3 or not len(a) or a.shape!=b.shape or not np.all(np.isfinite(a)&np.isfinite(b)):
        raise ValueError('Incompatible inference arrays')
    results=[]
    for u,v in zip(a,b,strict=True):
        x,y=u.astype('d').ravel(),v.astype('d').ravel()
        if x.std()<1.e-9 or y.std()<1.e-9:
            raise ValueError('No relative depth variation')
        results.append(dict(correlation=float(np.corrcoef(x,y)[0,1]),
            max_absolute=float(abs(x-y).max()),relative_rmse=float(np.linalg.norm(x-y)/np.linalg.norm(x))))
    return results


def geometry(a,b):
    if (a['v'].shape!=b['v'].shape or a['v'].ndim!=2 or a['v'].shape[1]!=3 or
         not all(np.array_equal(a[k],b[k]) for k in ['q','uv'])):
        raise ValueError('Incompatible vertex or UV order')
    d=np.linalg.norm(a['v'].astype('d')-b['v'],axis=1)
    if not d.size or not np.isfinite(d).all():
        raise ValueError('Invalid surface')
    return dict(vertices=len(d),quads=len(b['q']),peak_mm=float(d.max()),
           rms_mm=float(np.sqrt(np.mean(d**2))),median_mm=float(np.median(d)))


def backends(env,network,devices,cpu):
    if not devices or network['name']!='Depth-Anything-V2-Small-hf':
        return False
    if cpu:
        return (env['render']['cycles']=='CPU' and devices=={'CPU'} and
             network['device']=='CPU' and network['hip'] is None and network['torch'].endswith('+cpu'))
    return bool(env['render']['cycles']=='HIP' and devices=={'GPU'} and
             network['device']!='CPU' and network['hip'])


def record(base,cpu):
    ledger=Journal(base)
    folder=base/'checkpoints'
    stages='environment photos fit contour relief surfaces skin features groom feedback depth'.split()
    if list(ledger.tasks)[:len(stages)]!=stages:
        raise ValueError('Different stage prefix')
    for name in stages:
        if not ledger.valid(name,ledger.tasks[name]['signature']):
            raise ValueError('Unverified stage '+name)
    view=read(base/'reports/photos.json')
    photos={p['file']:p['sha256'] for p in view['photos']}
    if not photos or not all(digest(ROOT/k)==v for k,v in photos.items()):
        raise ValueError('Changed photograph')
    env=read(base/'reports/environment.json')
    log=read(folder/'feedback/search.json')
    rows=log['rounds']
    devices=set()
    for trial in rows:
        d=folder/'feedback'/trial['version']
        scene=read(d/'scene.json')
        metrics=read(d/'metrics.json')
        devices.add(scene['device'])
        if (not (d/'portrait.blend').is_file() or trial['loss']!=metrics['loss']
             or trial['identity_cosine']!=metrics['identity_cosine'] or
             trial['landmark_px']!=metrics['render_landmarks']['mean_px'] or
             trial['skin_deltaE']!=metrics['regions']['skin']['delta_e76']):
            raise ValueError('Unmatched feedback result')
    network=read(folder/'depth/network.json')
    depth=read(folder/'depth/check.json')
    if (not backends(env,network,devices,cpu) or not depth['compatible']
            or log['best']!=depth['parent'] or not rows):
        raise ValueError('The intended path was not used through depth')
    return dict(photos=photos,stages=stages,registered=sum(len(ledger.tasks[k]['products']) for k in stages),
                renderer=env['render']['cycles'],search=log,network=network,depth=depth,
                ledger=str((folder/'stages.json').relative_to(ROOT)))


def compare(main,cpu):
    m,n=record(main,False),record(cpu,True)
    if m['photos']!=n['photos'] or main.samefile(cpu):
        raise ValueError('Requires the same photos and different archives')
    def load(key):
        return tuple(np.load(root/'checkpoints'/key) for root in (main,cpu))
    a,b=load('01_pca/geometry.npz')
    same={key:bool(np.array_equal(a[key],b[key])) for key in ['identity','expressions','posed','neutral']}
    surface=geometry(*load('04_surface/view0_level1.npz'))
    if not np.array_equal(*load('depth/source.npy')):
        raise ValueError('Inconsistent network input')
    depth=compare_depth(*load('depth/source_disparity.npy'))
    return dict(hip=m,cpu=n,identical_initial=same,geometry=surface,disparities=depth)


def publish(report,out):
    write(out/'measurements.json',report)
    a,b=report['hip'],report['cpu']
    info=report['geometry']
    lines=['# CPU 与 HIP 复测','',
           '在独立空目录中从同一原始照片启动，指定 CPU 版本的 PyTorch 并强制 Cycles 使用 CPU。对照范围从环境检测到首轮反馈后的 Depth Anything V2 估计。后续精修和正式交付不计入本表。','',
           '| 测量 | HIP | CPU |','| --- | ---: | ---: |',
           f"| 计算设备 | {a['network']['device']} | {b['network']['device']} |",
           f"| PyTorch | {a['network']['torch']} | {b['network']['torch']} |",
           f"| 通过验证的阶段数 | {len(a['stages'])} | {len(b['stages'])} |",
           f"| 日志登记的产物数 | {a['registered']} | {b['registered']} |",
           f"| 实际 Cycles 反馈轮数 | {len(a['search']['rounds'])} | {len(b['search']['rounds'])} |"]
    for k,title in [('identity_cosine','SFace 余弦'),('landmark_px','关键点均差 px'),('skin_deltaE','皮肤 ΔE76')]:
        vals=[next(q[k] for q in x['search']['rounds'] if q['version']==x['search']['best']) for x in [a,b]]
        lines.append(f'| 各自选中轮次的{title} | {vals[0]:.5f} | {vals[1]:.5f} |')
    labels='、'.join(name for name,value in report['identical_initial'].items() if value)
    lines+=['',f"初始拟合中逐项相等的数组包括 {labels}。比较 {info['vertices']:,} 个同序顶点，初始细分表面的最大位置差为 {info['peak_mm']:.8f} mm，拓扑与 UV 顺序一致。",
           f"同一张照片的 {len(report['disparities'])} 组相对深度推理中，最大相对均方根差为 {max(x['relative_rmse'] for x in report['disparities']):.3g}。这些数值只度量计算路径之间的差异，不能解释为脸部的实际毫米精度。",'',
           '[两次实验的逐轮结果](measurements.json)','']
    for label,data in [('HIP',a),('CPU',b)]:
        dst=(ROOT/data['ledger']).parent/'feedback'/data['search']['best']/'comparison.png'
        lines.append(f"- [{label} 选中轮次的原照与渲染]({os.path.relpath(dst,out)})")
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    result=compare(ROOT,ROOT/'.cache/headless-cpu')
    publish(result,REPORT/'studies/cpu')
    print('Compared',result['geometry'],result['identical_initial'])
