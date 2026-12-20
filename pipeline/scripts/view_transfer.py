"""Re-detection across independent Cycles cameras. No subject depth is measured here."""
import numpy as np

VIEWS=('left45','front','right45')
REGIONS={
    'eye_left': (33,133,159,145),
    'eye_right': (362,263,386,374),
    'brows': (70,105,107,336,334,300),
    'nose': (168,6,197,4,1,98,327,2),
    'lips': (61,291,0,13,14,17,37,267),
    'chin': (18,200,152)
}


def indices():
    return [i for group in REGIONS.values() for i in group]


def unproject(positions,camera,edge):
    """Inverse of the measured vertical 36 mm studio gate, with resized pixel centres."""
    w,h=camera['resolution']
    mat=np.asarray(camera['camera_matrix'],float)
    points=np.asarray(positions,float)
    if (camera['eye'] not in {'Portrait • '+n for n in VIEWS} or min(w,h,edge)<1 or
            not 0.<camera['lens_mm']<1.e5 or mat.shape!=(4,4) or not np.isfinite(mat).all() or
            not np.allclose(mat[3],[0.,0.,0.,1.]) or not np.isclose(np.linalg.det(mat[:3,:3]),1.) or
            not np.allclose(mat[:3,:3].T@mat[:3,:3],np.eye(3),atol=1.e-5) or
            points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all()):
        raise ValueError('Invalid portrait gate or measurements')
    size=np.round(np.array([w,h])*edge/max(w,h))
    if min(size)<1:
        raise ValueError('Empty image')
    focal=camera['lens_mm']*h/36.
    uv=((points+.5)/size-.5)*[w,-h]/focal
    directions=np.column_stack([uv,-np.ones(len(uv))])@mat[:3,:3].T
    return mat[:3,3],directions/np.linalg.norm(directions,axis=1)[:,None]


def intersections(a,b):
    """Midpoint of the shortest segments connecting paired rays."""
    p,u=a
    q,v=b
    uv=(u*v).sum(1)
    divisor=1.-uv*uv
    if u.shape!=v.shape or np.linalg.norm(p-q)<1.e-4 or np.min(divisor)<1.e-4:
        raise ValueError('Degenerate stereo geometry')
    A=u@(q-p)
    B=v@(q-p)
    t=(A-uv*B)/divisor
    s=(uv*A-B)/divisor
    if np.minimum(t,s).min()<=0.:
        raise ValueError('A landmark is behind a fitting camera')
    return .5*(p+q+u*t[:,None]+v*s[:,None])


def transfer(points,cameras,edge):
    """Predict every named observation from the other two. No residual trimming."""
    from .quality_report import sensor_points
    if (set(points)!=set(cameras) or set(cameras)!=set(VIEWS) or
            any(cameras[n]['eye']!='Portrait • '+n or np.shape(points[n])!=(len(indices()),2) for n in VIEWS)):
        raise ValueError('A complete and ordered stereo test is required')
    rays={k:unproject(points[k],cameras[k],edge) for k in VIEWS}
    rows={}
    for target in VIEWS:
        other=[k for k in VIEWS if k!=target]
        xyz=intersections(*[rays[k] for k in other])
        xy,_,size=sensor_points(xyz,cameras[target],edge)
        errors=np.linalg.norm(points[target]-xy,axis=1)
        start=0
        regions={}
        for name,ids in REGIONS.items():
            vals=errors[start:start+len(ids)]
            regions[name]=dict(median=float(np.median(vals)),q90=float(np.percentile(vals,90)))
            start+=len(ids)
        median=float(np.median(errors))
        rows[target]=dict(used=other,estimated=xy.tolist(),seen=np.asarray(points[target]).tolist(),
            median=median,normalized_percent=median*100./max(size),size=list(size),
            q90=float(np.percentile(errors,90)),regions=regions)
    return rows


ALL=VIEWS+('bare_front',)
GATE=('eye','lens_mm','resolution','camera_matrix')


def reduce_trials(rows,edge,minimum,count):
    """Use identical successful perturbations for the four renders and the reference."""
    from .stability import describe
    if set(rows)!=set(ALL) or not 1<=minimum<=count:
        raise ValueError('A paired frontal control and two obliques are required')
    gates={k:{key:rows[k]['camera'][key] for key in GATE} for k in ALL}
    if gates['front']!=gates['bare_front']:
        raise ValueError('The no-glasses control has a different viewpoint')
    lookup={}
    for k in ALL:
        items=rows[k]['observations']
        data={r['id']:r for r in items}
        if (len(data)!=len(items) or any(type(i) is not int or not 0<=i<count for i in data)
                or gates[k]['eye']!='Portrait • '+('front' if k=='bare_front' else k)):
            raise ValueError('Missing view or repeated sampling index')
        for r in items:
            if (not -1.0000001<=r['cosine']<=1.0000001 or
                    np.shape(r['points'])!=(len(indices()),2) or not np.isfinite(r['points']).all()):
                raise ValueError('Invalid identity or landmark reading')
        lookup[k]=data
    valid=sorted(set.intersection(*(set(data) for data in lookup.values())))
    if len(valid)<minimum:
        return dict(status='insufficient',common=valid,counts={k:len(lookup[k]) for k in ALL})
    summary={k:describe([lookup[k][i]['cosine'] for i in valid]) for k in ALL}
    coords={k:np.array([lookup[k][i]['points'] for i in valid]) for k in ALL}
    mid={k:np.median(points,axis=0) for k,points in coords.items()}
    offset=mid['front']-mid['bare_front']
    optics=describe(np.linalg.norm(offset,axis=1))
    optics.update(glasses=mid['front'].tolist(),bare=mid['bare_front'].tolist())
    obs=transfer({k:mid[k] for k in VIEWS},{k:gates[k] for k in VIEWS},edge)
    for k,item in obs.items():
        deviations=np.linalg.norm(coords[k]-mid[k],axis=2)
        item['jitter']=float(np.median(deviations))
        item['high_jitter']=float(np.percentile(deviations,90))
    return dict(status='measured',identity=summary,observations=obs,common=valid,optical=optics)


def proof(spec,rows):
    """Freeze raw two-dimensional samples and cosine values. Never save descriptors."""
    import json
    from .common import _plain
    from .journal import signature
    if any(spec['images'][k]['camera']!=rows[k]['camera'] for k in ALL):
        raise ValueError('Unexpected camera in observed points')
    cfg=spec['probes']
    summary=reduce_trials(rows,spec['edge'],cfg['minimum'],len(cfg['probes']))
    summary=json.loads(json.dumps(summary,default=_plain,allow_nan=False))
    return dict(spec=spec,rows=rows,summary=summary,record=signature(spec,rows,[]))


def recover(data,spec):
    if data.get('spec')!=spec or data!=proof(spec,data['rows']):
        raise ValueError('The rendered stereo evidence does not match its source')
    return data['summary']


def sources(version,folder,photo,edge,release):
    from .common import MODELS,ROOT,digest,read
    from .stability import OPT
    images={}
    for name in ALL:
        path=folder/(name+'.png')
        camera=read(path.with_suffix('.json'))
        file_sha=digest(path)
        if (camera['version']!=version or camera['image']!=path.name or
                max(camera['resolution'])<edge or (release and camera['sha256']!=file_sha)):
            raise ValueError('Incorrect portrait frame '+name)
        images[name]=dict(sha=file_sha,settings=digest(path.with_suffix('.json')),
            camera={field:camera[field] for field in GATE})
    return dict(images=images,photo=photo,version=version,edge=edge,indices={k:list(v) for k,v in REGIONS.items()},
        probes=OPT,weights={name:digest(MODELS/name) for name in
                     ['face_landmarker.task','face_recognition_sface_2021dec.onnx']},
        detector={name:digest(ROOT/'scripts'/name) for name in
                  ['analyze_photos.py','stability.py','view_transfer.py','quality_report.py']})


def capture(spec,folder,photo):
    import cv2 as cv
    from .common import MODELS
    from .analyze_photos import detector
    from .stability import observe
    option=spec['probes']
    cv.setNumThreads(4)
    recognizer=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
    rows={}
    with detector() as model:
        _,reference=observe(photo,model,recognizer,option)
        for k in ALL:
            cam=spec['images'][k]['camera']
            pixels=cv.imread(str(folder/(k+'.png')),cv.IMREAD_COLOR)
            if pixels is None or list(pixels.shape[1::-1])!=cam['resolution']:
                raise ValueError('Frame dimensions changed for '+k)
            w,h=cam['resolution']
            size=tuple(round(t*spec['edge']/max(w,h)) for t in (w,h))
            frame=cv.cvtColor(cv.resize(pixels,size,interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
            pts,features=observe(frame,model,recognizer,option)
            common=sorted(reference.keys()&features.keys())
            observations=[dict(id=i,cosine=float(reference[i]@features[i]),
                         points=(pts[i][indices(),:2]-.5).tolist()) for i in common]
            rows[k]=dict(camera=cam,observations=observations)
    return proof(spec,rows)


def study(version,folder,record,edge,*,build=False,release=True):
    from .analyze_photos import selected
    from .common import read,write
    photo=selected()[0]
    spec=sources(version,folder,photo['row']['sha256'],edge,release)
    if build and (not record.is_file() or read(record).get('spec')!=spec):
        write(record,capture(spec,folder,photo['rgb']))
    return recover(read(record),spec)


def page(record,folder,base,surface=None):
    """Supply file-relative paths to the real renders and use only vector overlays."""
    import json
    from .common import ROOT,read
    from .quality_report import relative
    src=read(record)
    spec=src['spec']
    content=dict(version=spec['version'],summary=src['summary'],edge=spec['edge'],
                 groups=REGIONS,details=relative(base,record),surface=surface,
                 paths={k:relative(base,folder/(k+'.png')) for k in ALL})
    template=(ROOT/'scripts/view_transfer.html').read_text(encoding='utf-8')
    payload=json.dumps(content,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    return template.replace('@@TRANSFER@@',payload)


def publish(version,folder,base,*,build=False,release=True,edge=None):
    from .common import digest,ROOT,read
    cfg=read(ROOT/'configs/view-transfer.json')
    if edge is None:
        edge=cfg['edge']
    dest=base/'views.html'
    record=base/'transfer.json'
    result=study(version,folder,record,edge,build=build,release=release)
    from .common import write
    anchors=base/'transfer_surface.json'
    surface=None
    if result['status']=='measured':
        surface=geometry(version,result['observations'],record,cfg['occlusion_tolerance_mm'])
        surface['source']=digest(record)
    if build:
        write(anchors,dict(surface=surface))
    if read(anchors)!=dict(surface=surface):
        raise ValueError('Different control mesh or visible sample set')
    html=page(record,folder,base,surface)
    if build:
        dest.write_text(html,encoding='utf-8')
    if dest.read_text(encoding='utf-8')!=html:
        raise ValueError('Different visual evidence in camera transfer review')
    return dict(summary=result,record=digest(record),surface=surface,html=digest(dest),edge=edge)


def notes(audit):
    result=audit['summary']
    edge=audit['edge']
    n=len(result['common'])
    lines=['### 渲染间的跨视角检查','',
        f'三张棚拍图分别留出一个机位，用另外两张的对应点和相机矩阵三角化，再投回留出图。'
        f'以长边 {edge} px 统一测量。每个机位只用共同检出的人脸，共有 {n} 组成对扰动。'
        '[定位叠图](final/views.html) · [原始检测记录](final/transfer.json)','']
    if result['status']!='measured':
        return lines+['有效的共同检测不足，未报告跨视角数值。','']
    lines+=['| 棚拍机位 | 对原照 SFace 中位数 | 位置偏差中位数 | 位置偏差 P90 | 检测抖动中位数 |',
            '|---|---:|---:|---:|---:|']
    for k,label in zip(ALL,('左 45°','正面','右 45°','正面摘镜')):
        face=result['identity'][k]
        p=result['observations'].get(k)
        numbers=(f"{p['median']:.2f} px | {p['q90']:.2f} px | {p['jitter']:.2f} px" if p else '— | — | —')
        lines.append(f"| {label} | {face['median']:.4f} | {numbers} |")
    surface=audit['surface']
    lines+=['','将正面检测点沿原相机射线投到编辑网格，再投到两侧。若另一个表面先挡住该点，'
        f"且两个交点相距超过 {surface['occlusion_tolerance_mm']} mm，标记为遮挡。"
        '不计眼镜、毛发、独立眼球或细分位移造成的光路变化。'
        '[网格投影记录](final/transfer_surface.json)','']
    for k,label in [('left45','左 45°'),('right45','右 45°')]:
        row=surface['views'][k]
        hit=[r for r in row['locations'] if r['code']=='visible']
        if not hit:
            lines.append(f'- {label} 未取得可用的正面投影点。')
            continue
        peak=max(hit,key=lambda r:r['offset'])
        lines.append(f"- {label} 有 {row['visible']} 个可见点、{row['occluded']} 个遮挡点和 {row['missed']} 个无交点的位置。"
            f"可见点距检测位置的中位数为 {row['median']:.2f} px，最大为 {peak['offset']:.2f} px"
            f"（MediaPipe 第 {indices()[peak['index']]} 号点）。")
    return lines+['',f"戴镜与摘镜正面的检测点距离中位数为 {result['optical']['median']:.2f} px。"
        '这些是同一模型的合成图。检测器对透视、反光和遮挡敏感，尤其是侧脸与下颌。'
        '该偏差包含检测器误差，不能用于推断本人侧脸深度或几何精度。','']


def extend(stage):
    from .common import ROOT
    from dataclasses import replace
    if stage.label!='report':
        return stage
    return replace(stage,files=stage.files+[ROOT/'scripts/view_transfer.py',
        ROOT/'scripts/view_transfer.html',ROOT/'configs/view-transfer.json'])


def contacts(world,triangles,camera,queries,edge):
    """Intersect subpixel rays with the frontmost control surface without snapping to pixels."""
    from .quality_report import sensor_points
    xy,depth,_=sensor_points(world,camera,edge)
    projected=xy[triangles]
    lower=projected.min(axis=1)-1.e-7
    upper=projected.max(axis=1)+1.e-7
    result=np.full((len(queries),3),np.nan)
    for i,(x,y) in enumerate(queries):
        f=triangles[(x>=lower[:,0])&(y>=lower[:,1])&(x<=upper[:,0])&(y<=upper[:,1])]
        if not len(f):
            continue
        (ax,ay),(bx,by),(cx,cy)=xy[f].transpose(1,2,0)
        det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        with np.errstate(divide='ignore',invalid='ignore'):
            s=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det
            t=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det
            weights=np.column_stack([s,t,1-s-t])
        ok=(np.abs(det)>1.e-10)&(weights.min(axis=1)>=-1.e-7)
        if not ok.any():
            continue
        f=f[ok]
        w=weights[ok]/depth[f]
        j=np.argmax(w.sum(axis=1))
        result[i]=w[j]@world[f[j]]/w[j].sum()
    return result


def surface_check(observed,cameras,edge,world,triangles,tolerance_mm):
    """Back-project frontal detections once, then test oblique cameras for self-occlusion."""
    from .quality_report import sensor_points
    front=np.asarray(observed['front']['seen'])
    if not .01<=tolerance_mm<=1 or front.shape!=(len(indices()),2):
        raise ValueError('Invalid surface audit settings')
    xyz=contacts(world,triangles,cameras['front'],front,edge)
    ids=np.nonzero(np.isfinite(xyz).all(axis=1))[0]
    if not len(ids):
        raise ValueError('No reference landmarks on the registered surface')
    anchors=xyz[ids]
    reprojected=sensor_points(anchors,cameras['front'],edge)[0]
    if np.max(np.abs(reprojected-front[ids]))>1.e-5:
        raise ValueError('Front camera not on its measured ray')
    labels=[k for k,items in REGIONS.items() for _ in items]
    summary={}
    for k in ['left45','right45']:
        seen=np.asarray(observed[k]['seen'])
        projected=sensor_points(anchors,cameras[k],edge)[0]
        actual=contacts(world,triangles,cameras[k],projected,edge)
        separation=np.linalg.norm(anchors-actual,axis=1)*1000.
        visible=separation<=tolerance_mm
        residual=np.linalg.norm(seen[ids]-projected,axis=1)
        valid=residual[visible]
        points=[]
        for i,item in enumerate(projected):
            code='visible' if visible[i] else ('occluded' if np.isfinite(separation[i]) else 'missed')
            points.append(dict(index=int(ids[i]),group=labels[ids[i]],position=item.tolist(),code=code,
                offset=float(residual[i]) if visible[i] else None))
        occ=sum(r['code']=='occluded' for r in points)
        summary[k]=dict(visible=len(valid),occluded=occ,missed=len(front)-occ-len(valid),
            median=float(np.median(valid)) if len(valid) else None,
            q90=float(np.percentile(valid,90)) if len(valid) else None,locations=points)
    return summary


def geometry(version,observations,record,tolerance_mm):
    from .common import CP,read,digest
    from .face_model import triangulate
    delta=CP/'feedback'/version/'delta.npy'
    base=CP/'04_surface/view0_level1.npz'
    with np.load(base) as raw:
        world=(raw['v'].astype('d')+np.load(delta))[:,[0,2,1]]*[.001,-.001,.001]
        triangles=triangulate(raw['q'])
    proof=read(record)
    cameras={k:proof['rows'][k]['camera'] for k in VIEWS}
    rows=surface_check(observations,cameras,proof['spec']['edge'],world,triangles,tolerance_mm)
    return dict(occlusion_tolerance_mm=tolerance_mm,cage=digest(base),delta=digest(delta),views=rows)
