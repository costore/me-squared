"""Process isolation, resource accounting and Cycles HIP recovery."""
from datetime import datetime,timezone
import os, sys, time, subprocess
from pathlib import Path
import psutil
import fcntl
from contextlib import contextmanager,nullcontext
from .common import ROOT,REPORT,BLENDER,CONFIG,read,write
from .check_environment import gpu_counters


@contextmanager
def graphics_slot(path=ROOT/'.cache/graphics.lock'):
    # Avoid two independent runs racing for HIP queues and unified memory.
    # No persistent owner remains when a process exits.
    with Path(path).open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        yield


def memory_bytes(p):
    try:
        rss=p.memory_info().rss
        for child in p.children(recursive=True):
            try:
                rss+=child.memory_info().rss
            except psutil.Error:
                pass
        return rss
    except psutil.Error:
        return 0


def execute(command,log,name,env=None,stall_seconds=0):
    log=Path(log)
    log.parent.mkdir(exist_ok=True,parents=True)
    args=[str(x) for x in command]
    start=time.monotonic()
    row=dict(task=name,started=datetime.now(timezone.utc).isoformat(),args=args,
             peak_rss_bytes=0,peak_gpu={},system_counters_before=gpu_counters(),
             gpu_scope='DRM card totals, includes concurrent applications')
    print('Running',name,'→',log,flush=True)
    with log.open('wb') as stream:
        child=subprocess.Popen(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                               env=env,stdin=subprocess.DEVNULL)
        p=psutil.Process(child.pid)
        progress=time.monotonic()
        count=0
        try:
            while True:
                row['peak_rss_bytes']=max(row['peak_rss_bytes'],memory_bytes(p))
                for k,v in gpu_counters().items():
                    row['peak_gpu'][k]=max(v,row['peak_gpu'].get(k,0))
                try:
                    child.wait(timeout=.5)
                    break
                except subprocess.TimeoutExpired:
                    if stall_seconds>0:
                        # Cycles flushes each sample group. A healthy, long image
                        # can take hours, so use inactivity rather than wall time.
                        size=os.fstat(stream.fileno()).st_size
                        if size!=count:
                            count,progress=size,time.monotonic()
                        stalled=time.monotonic()-progress
                        if stalled>stall_seconds:
                            row['stall_s']=round(stalled,3)
                            child.terminate()
                            try:
                                child.wait(timeout=12.)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            break
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            row.update(returncode=child.returncode,elapsed_s=round(time.monotonic()-start,3))
            write(log.with_suffix('.stats.json'),row)
    if row.get('stall_s'):
        raise RuntimeError(f"{name} stalled after {row['stall_s']}s without output. {log}")
    if row['returncode']:
        with log.open('rb') as stream:
            stream.seek(max(0,log.stat().st_size-1400))
            tail=stream.read().decode('utf8','replace')
        raise RuntimeError(f"{name} exited {row['returncode']}. {log}\n{tail}")
    return row


def python(name,module,*args,log=None):
    return execute([sys.executable,'-u','-m','scripts.'+module,*args],
                   log or REPORT/'logs'/(name+'.log'),name)


def blender(name,script,*args,file=None,log=None):
    target=Path(log) if log else REPORT/'logs'/(name+'.log')
    workers=str(max(1,min(os.cpu_count() or 1,CONFIG['render']['threads'])))
    cmd=[BLENDER,'-b','-t',workers,'--factory-startup','--disable-autoexec']
    if file:
        cmd.append(file)
    cmd.extend(['--python-exit-code','1','--python',ROOT/'scripts'/(script+'.py')])
    if args:
        cmd+=['--',*args]
    preferred=os.getenv('PORTRAIT_DEVICE') or read(REPORT/'environment.json')['render']['cycles']
    deadline=float(os.getenv('PORTRAIT_HIP_STALL_SECONDS','240')) if preferred.upper()=='HIP' else 0.
    try:
        with (graphics_slot() if preferred.upper()=='HIP' else nullcontext()):
            return execute(cmd,target,name,stall_seconds=deadline)
    except RuntimeError:
        if preferred.upper()!='HIP':
            raise
        # Retain both execution logs. Never treat a Python script error as a GPU fault.
        with target.open('rb') as stream:
            stream.seek(max(0,target.stat().st_size-4096))
            tail=stream.read().decode('utf8','replace')
        if 'Traceback (most recent call last)' in tail and not any(
            s in tail.lower() for s in ['hip','out of memory','device error','gpu']):
            raise
        print('Retrying on CPU',name,flush=True)
        return execute(cmd,target.with_suffix('.cpu.log'),name+'-cpu',dict(os.environ,PORTRAIT_DEVICE='CPU'))
