"""Keep the single HIP slot productive when one view needs CPU recovery."""
import concurrent.futures as futures
import json
from pathlib import Path
import sys
from .common import ROOT,read

OPT=read(ROOT/'configs/plate-queue.json')


def slots(backend,available,n,opt=OPT):
    if n<=0 or backend.upper()!='HIP' or available<opt['minimum_free_gib']*(1024**3):
        return 1
    return max(1,min(n,2,opt['workers']))


def plan(items):
    jobs=list(items)
    names=set()
    for _,key,_ in jobs:
        if key in names or not key or not key.replace('_','').isalnum() or Path(key).name!=key:
            raise ValueError('Duplicate or invalid view name')
        names.add(key)
    return jobs


def queue(items,limit,worker):
    """No more than two Python launchers. A failed plate stops new work."""
    if limit<1:
        raise ValueError('Expected positive parallelism')
    jobs=list(items)
    results=[None]*len(jobs)
    with futures.ThreadPoolExecutor(max_workers=limit) as pool:
        tasks={}
        cursor=0
        while tasks or cursor<len(jobs):
            while len(tasks)<limit and cursor<len(jobs):
                tasks[pool.submit(worker,jobs[cursor])]=cursor
                cursor+=1
            done,_=futures.wait(tasks,return_when=futures.FIRST_COMPLETED)
            for task in done:
                results[tasks.pop(task)]=task.result()
    return results


def run(items,storage,out):
    import psutil
    from .plates import request,fresh
    from .runtime import execute
    from .production_batches import preferred
    jobs=plan(items)
    storage.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    count=slots(preferred(),psutil.virtual_memory().available,len(jobs))
    print('Still workers',count,'HIP slots',1,flush=True)
    def launch(job):
        source,key,options=job
        cmd=[sys.executable,'-u','-m','scripts.plate_queue',source,key,
             json.dumps(options),storage,out]
        path=out/(key+'.png')
        expected=request(source,key,options['edge'],options['samples'],options['maximum'],options['margin'])
        if not fresh(path,expected):
            execute(cmd,storage/key/'job.log','stills-'+key)
        if not fresh(path,expected):
            raise ValueError('Incomplete render job '+key)
        data=read(path.with_suffix('.json'))
        print(key,data['resolution'],data['seconds'],data['device'],flush=True)
        return data
    return queue(jobs,count,launch)


def render(source,name,options,storage,out,opt=OPT):
    # Each process has its own PORTRAIT_DEVICE, so a CPU retry cannot
    # change the device requested by a neighbouring view.
    from .production_batches import OPT as base,plate
    plan([(source,name,options)])
    batch=dict(base,tiles=opt['hip_batch'],max_fallbacks=opt['maximum_cpu_fallbacks'])
    if min(batch['tiles'],batch['max_fallbacks'])<1:
        raise ValueError('Invalid production batch')
    return plate(source,name,**options,storage=storage,out=out,opt=batch)


if __name__=='__main__':
    scene,name,settings,frames,dst=sys.argv[1:]
    render(Path(scene),name,json.loads(settings),Path(frames),Path(dst))
