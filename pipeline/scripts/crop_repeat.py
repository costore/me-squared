"""Further crop perturbations after comparing physical scenes. No release decisions are changed."""
import numpy as np
from .common import ROOT,CP,REPORT,read,write,digest
from . import stability

OPT=read(ROOT/'configs/crop-repeat.json')


def design(opt=OPT):
    from scipy.stats import qmc
    points=qmc.Sobol(4,scramble=True,seed=opt['seed']).random_base2(opt['power'])
    shifts=(2.*points-1.)*np.asarray(opt['bound'])
    config=np.round(np.stack([shifts,-shifts],axis=1).reshape(-1,4)+[1.,0.,0.,0.],10)
    if (len(np.unique(config,axis=0))!=len(config) or
          set(map(tuple,config))&set(map(tuple,stability.OPT['probes']))):
        raise ValueError('Previously selected camera perturbation in the diagnostic set')
    return dict(columns=stability.OPT['columns'],probes=config.tolist(),minimum=opt['complete'])


def paired(native,plate,base,opt=OPT):
    if base not in native or set(native)!=set(plate):
        raise ValueError('Missing matched portrait')
    indices=set(range(2**(opt['power']+1)))
    records={}
    for size,group in [('native',native),('plate',plate)]:
        table={}
        for key,data in group.items():
            rows=data['observed']
            samples={x['index']:[x['sface'],x['landmarks']] for x in rows}
            if len(rows)!=len(samples) or not all(0<=j<2**(opt['power']+1) for j in samples):
                raise ValueError('Unpaired camera measurement')
            indices&=samples.keys()
            table[key]=samples
        records[size]=table
    ids=sorted(i for i in indices if (i^1) in indices)
    if len(ids)<opt['complete']:
        raise ValueError('Too few symmetric perturbation pairs for a comparison')
    result=dict(base=base,indices=ids,common=len(ids))
    for size,group in records.items():
        values={key:np.array([q[i] for i in ids],float) for key,q in group.items()}
        result[size]={}
        for key,data in values.items():
            delta=data-values[base]
            if not np.isfinite(delta).all():
                raise ValueError('Unknown or nonfinite diagnostic')
            row={}
            for n,label in enumerate(('identity','landmark')):
                changes=delta[:,n]
                row[label]=dict(median=float(np.median(data[:,n])),delta=float(np.median(changes)),
                   wins=int(np.sum(changes<0.) if n else np.sum(changes>0.)),
                   q10=float(np.percentile(changes,10)),q90=float(np.percentile(changes,90)))
            result[size][key]=row
    return result


def repeat(archive,label,extra=(),opt=OPT):
    from .study_fork import locked
    from .strand_review import archive as frame_proof,check_choice,full
    from .analyze_photos import selected
    if not archive.resolve().is_relative_to(ROOT/'checkpoints/rehearsal') or not label.isidentifier():
        raise ValueError('Only a separate measurement archive may be used')
    original=archive/'rehearsal/selection'/label/'choice.json'
    record=read(original)
    rank=check_choice(record)
    names=list(record['order'])
    for name in extra:
        if not name.isidentifier() or name in names:
            raise ValueError('Invalid alternative scene')
        names.append(name)
    out=REPORT/'studies'/'sensitivity'/label
    out.mkdir(exist_ok=True,parents=True)
    root=archive/'rehearsal/response'
    spec=design(opt)
    cameras=[]
    files={}
    original_set={}
    prints={}
    for key in names:
        native=archive/'feedback'/key
        a=full(native,out)
        b,meta=frame_proof(root/key,out)
        cameras.append(meta)
        if b['parent']!=a['scene']['sha'] or record['scene_sha'].get(key,b['parent'])!=b['parent']:
            raise ValueError('Surface changed before the second crop review')
        files[key]=dict(native=a,plate=b)
        original_set[key]=native/'matched.png'
        prints[key]=root/key/'renders/reference.png'
    if locked(cameras)!=record['locked']:
        raise ValueError('Different camera or response during repeat assessment')
    runs=[]
    inputs=selected()[0]['row']['sha256']
    proofs={}
    for stage,sources in [('native',original_set),('large',prints)]:
        place=out/stage
        path=place/'stability.json'
        if path.exists():
            q=read(path)['spec']
            if q['settings']!=spec or q['photo']!=inputs or q['inputs']!={k:digest(v) for k,v in sources.items()}:
                raise ValueError('Use only the original inputs for a resumed diagnostic')
        stability.compare(sources,place,spec)
        result=read(path)
        if result['spec']['photo']!=inputs or list(result['runs'])!=names:
            raise ValueError('Incomplete diagnostic')
        for k,v in result['runs'].items():
            if (v['pairs']!=len(v['observed']) or v['tested']!=len(spec['probes'])
                or result['spec']['inputs'][k]!=digest(sources[k])):
                raise ValueError('Unverified point correspondence')
        runs.append(result['runs'])
        proofs[stage]=dict(assessment=digest(path),fields={k:digest(place/(k+'.npz')) for k in names})
    data=paired(*runs,rank['best'],opt)
    report=dict(result=data,settings=spec,original=digest(original),renders=files,source=inputs,proofs=proofs)
    output=out/'diagnostic.json'
    if not output.is_file():
        write(output,report)
    if read(output)!=report:
        raise ValueError('Changed measured offsets or evidence')
    summary(out,data)
    return data


def summary(folder,report):
    lines=['# 整脸裁切复核','',f"基线为 {report['base']}。两种尺寸都保留 {report['common']} 次对应测量。",
        '这些扰动与入围时使用的 17 组不同。原照和渲染图使用相同仿射变化，检测结果映射回原照坐标，再取原始像素做人脸特征比对。位置、旋转和缩放均成正反对出现。复核只检查单张照片上的敏感性，不参与选型。','',
        '表中列出测量中位数和每组成对差值的中位数，括号内为成对差值的 10% 和 90% 分位。SFace 余弦升高和关键点误差下降表示更接近。分位范围不能解释为独立样本置信区间。','']
    for source,name in [('native','原始尺寸'),('plate','4K 渲染缩回原尺寸')]:
        lines+=['## '+name,'','| 版本 | SFace | 与基线的差 | 关键点均误差 px | 与基线的差 px |',
               '| --- | ---: | --- | ---: | --- |']
        def cell(q):
            return f"{q['median']:.5f} | {q['delta']:+.5f} ({q['q10']:+.5f}，{q['q90']:+.5f})"
        for k,row in report[source].items():
            lines.append(f"| {k} | {cell(row['identity'])} | {cell(row['landmark'])} |")
        lines.append('')
    lines.append('[完整记录](diagnostic.json) · [原照尺寸逐次测量](native/stability.json) · [4K 逐次测量](large/stability.json)')
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('label')
    p.add_argument('extra',nargs='*')
    args=p.parse_args()
    archive=ROOT/read(ROOT/'configs/strand-review.json')['archive']
    data=repeat(archive,args.label,args.extra)
    print('Diagnostic reference',data['base'],'paired runs',data['common'])
