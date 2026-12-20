"""Prove each file reopens and renders with no access to the project, photos or network."""
from pathlib import Path
import argparse,json,os,shutil,sys
import numpy as np
from .common import ROOT,BLENDER,CP,OUT,REPORT,MODELS,digest,read,write

OPT=read(ROOT/'configs/isolated-assets.json')
PROBE=ROOT/'scripts/probe_isolated.py'
NAMES={'edit':'.blend','neutral':'.blend','sculpt':'.blend','glb':'.glb'}


def invocation(blender,asset,output,probe,key,isolated,opt=OPT):
    if key not in NAMES or asset.suffix!=NAMES[key]:
        raise ValueError('Incorrect standalone model type')
    args=[str(blender),'-b','--factory-startup','--disable-autoexec','-t',str(opt['threads'])]
    if key!='glb':
        args.append(str(asset))
    return args+['--python-exit-code','1','-P',str(probe),'--',key,str(asset),str(output),
                 str(int(isolated)),json.dumps(opt,separators=(',',':'))]


def command(tool,blender,asset,out,key):
    blender,asset,out=[Path(v).resolve() for v in (blender,asset,out)]
    if (not asset.is_file() or not out.is_dir() or asset.is_relative_to(out)
         or out.is_relative_to(ROOT/'assets') or out in (ROOT,CP,MODELS,OUT,REPORT)
         or asset.is_relative_to(blender.parent) or out.is_relative_to(blender.parent)):
        raise ValueError('Only a private output directory may be writable')
    test=Path('/asset/character'+asset.suffix)
    work=Path('/result')
    probe=Path('/test.py')
    binary=Path('/application')/blender.name
    args=[str(tool),'--die-with-parent','--unshare-user','--unshare-net','--unshare-pid','--unshare-ipc',
          '--unshare-uts','--clearenv','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/home',
          '--setenv','HOME','/tmp','--setenv','PATH','/usr/bin:/bin','--setenv','LANG','C.UTF-8',
          '--setenv','OMP_NUM_THREADS',str(OPT['threads']),'--setenv','OPENBLAS_NUM_THREADS','1']
    for directory in ('/usr','/lib','/lib64','/etc/fonts','/etc/ld.so.cache','/sys/devices/system/cpu'):
        if Path(directory).exists():
            args+=['--ro-bind',directory,directory]
    args+=['--ro-bind',str(blender.parent),'/application','--ro-bind',str(asset),str(test),
           '--ro-bind',str(PROBE),str(probe),'--bind',str(out),str(work),'--chdir','/tmp','--']
    return args+invocation(binary,test,work,probe,key,True)


def verify_pixels(a,b):
    if (a.ndim!=3 or a.shape[2]!=3 or a.shape!=b.shape or a.dtype!=np.uint16 or b.dtype!=a.dtype
          or a.size<10000 or np.ptp(a)<1024):
        raise ValueError('No comparable untampered 16-bit portrait')
    loss=abs(a.astype(np.int32)-b)
    if loss.max()!=0:
        raise ValueError('Relocated render changed '+str((float(loss.mean()),int(loss.max()),int((loss>0).sum()))))
    return dict(equal=True,max_code=int(loss.max()),width=a.shape[1],height=a.shape[0])


def same_asset(a,b):
    expected={'digest','geometry','scenes','packed','pose'}
    return expected<=set(a) and a==b


def measure(asset,out,key,isolated):
    from .runtime import execute
    from .journal import signature
    dest=out/key/('alone' if isolated else 'workspace')
    dest.mkdir(exist_ok=True,parents=True)
    test=dest/'portrait.png'
    header=dest/'state.json'
    log=dest/'run.log'
    record=dest/'verified.json'
    source=digest(asset)
    tool=shutil.which('bwrap')
    if not tool:
        raise RuntimeError('This optional isolation test requires Linux bubblewrap')
    exe=Path(BLENDER).resolve()
    if isolated:
        args=command(tool,exe,asset,dest,key)
    else:
        args=invocation(exe,asset,dest,PROBE,key,isolated)
    # A single allowed core also fixes task scheduling for Embree construction and
    # dependencies not governed by Cycles' thread count.
    if OPT['threads']==1:
        args=['taskset','--cpu-list',str(sorted(os.sched_getaffinity(0))[-1]),*args]
    stamp=signature(source,dict(options=OPT,role=key,isolated=isolated,args=args),
                     [PROBE,Path(__file__),exe,Path(tool)])
    if (record.is_file() and read(record)['stamp']==stamp and
            test.is_file() and header.is_file() and log.is_file()):
        previous=read(record)
        if (previous['frame']!=digest(test) or previous['state']!=digest(header) or
                previous['log']!=digest(log)):
            raise ValueError('Changed portability evidence')
    else:
        execute(args,log,'Open '+key+(' in empty mount' if isolated else ' in project'),
                env=dict(os.environ,OMP_NUM_THREADS=str(OPT['threads']),OPENBLAS_NUM_THREADS='1'))
        if (read(header)['digest']!=source or digest(asset)!=source or
                'REOPENED '+key+' '+str(int(isolated)) not in log.read_text(errors='replace')):
            raise ValueError('Changed asset or incomplete offline run')
        write(record,dict(stamp=stamp,frame=digest(test),state=digest(header),log=digest(log)))
    return read(header),test


def verify(asset,out,key):
    import cv2 as cv
    from .analyze_photos import selected,detector,landmarks
    from .evaluate import recognize
    controls=measure(asset,out,key,False)
    isolated=measure(asset,out,key,True)
    if not same_asset(controls[0],isolated[0]):
        raise ValueError('The reopened file is different')
    state=isolated[0]
    xy=verify_pixels(*(cv.imread(str(arg),cv.IMREAD_UNCHANGED) for arg in (controls[1],isolated[1])))
    if (xy['width'],xy['height'])!=(OPT['width'],OPT['height']):
        raise ValueError('Standalone camera size changed')
    rgb=cv.cvtColor(cv.imread(str(isolated[1])),cv.COLOR_BGR2RGB)
    with detector() as model:
        points,_,_,n=landmarks(rgb,model)
    photo=selected()[0]
    score=float(recognize(photo['rgb'],photo['pts'])@recognize(rgb,points))
    if n!=1 or not np.isfinite(score) or points.shape[0]<468:
        raise ValueError('No usable head in isolated rendering')
    return dict(source=asset.relative_to(ROOT),observed=state,pixels=xy,
        files=[dict(path=path.relative_to(out),sha256=digest(path)) for path in (controls[1],isolated[1])],
        cosine=score,landmarks=len(points),photo=photo['row']['sha256'])


def save(out,items):
    document=out/'checks.json'
    write(document,dict(isolation='Linux bubblewrap',settings=OPT,records=items))
    labels=dict(edit='编辑版',neutral='中性版',sculpt='高模',glb='GLB 重新导入')
    lines=['# 单文件打开与渲染验证','',
       '每个文件先在项目内打开，再在禁用网络的独立挂载空间内打开。后者只提供这一个模型文件、Blender、测试脚本、基础系统文件和空白临时空间。无法读取原照、模型缓存、外置贴图或用户主目录。禁止运行场景内的自动脚本。','',
       '使用同一版 Blender 和 CPU 设置进行两次独立渲染，按 16 位 RGB 逐点检查。图为 480 × 640、12 次采样的小样，只验证能否独立使用。GLB 使用测试时新建的相机和灯光。人脸检测在隔离进程退出后用本地模型进行。','',
       '| 模型 | 贴图数 | 头部面数 | 特征点 | RGB 差值上限 | 文件 |',
       '| --- | ---: | ---: | ---: | ---: | --- |']
    for key,v in items.items():
        a,b=v['files']
        label=labels[key]
        s=v['observed']
        link=Path(os.path.relpath(ROOT/v['source'],out)).as_posix()
        lines.append(f"| [{label}]({link}) | {s['packed']} | {s['geometry']['faces']:,} | {v['landmarks']} | {v['pixels']['max_code']} | [项目内]({a['path']}) · [单文件]({b['path']}) |")
    lines+=['','[详细记录和文件校验值](checks.json)','',
            '验证结果限于本机的 Blender、操作系统和此次测试的文件版本。不同渲染器的光照及透明材质可能有差异。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=Path)
    args=parser.parse_args()
    if args.trial:
        folder=args.trial.resolve()
        if not folder.is_relative_to(ROOT/'checkpoints/rehearsal'):
            raise ValueError('Specify a separate trial archive')
        out=REPORT/'studies/standalone'/folder.parent.name
        tasks=OPT['trial']
    else:
        folder=OUT
        out=REPORT/'standalone'
        tasks=OPT['delivery']
    rows={}
    for key,file in tasks.items():
        asset=folder/file
        if asset.is_symlink() or not asset.is_file():
            raise ValueError('Expected a materialized local model')
        rows[key]=verify(asset,out,key)
        print('Identical pixels',key,rows[key]['cosine'],flush=True)
    save(out,rows)


if __name__=='__main__':
    main()
