"""Check actual HIP computation and a small Cycles render in isolated processes."""
import importlib.metadata
import platform
import glob
import os
from pathlib import Path
import sys
import subprocess
import shutil
import json
import psutil
from .common import ROOT, BLENDER, REPORT, CONFIG, write


def command(args, timeout=15):
    try:
        p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip() if p.returncode == 0 else (p.stderr or p.stdout).strip()[-650:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def gpu_counters():
    counters = {}
    for card in glob.glob('/sys/class/drm/card[0-9]*/device'):
        for name in ('gpu_busy_percent', 'mem_info_gtt_used', 'mem_info_vram_used',
                     'mem_info_vram_total', 'mem_info_gtt_total'):
            try:
                counters[Path(card).parent.name + '/' + name] = int((Path(card)/name).read_text())
            except (ValueError, OSError):
                pass
    return counters


def probe_host():
    cpu = next((r.split(':', 1)[-1].strip() for r in Path('/proc/cpuinfo').read_text().splitlines()
                if 'model name' in r), platform.processor())
    return dict(cpu=cpu, logical_cores=psutil.cpu_count(), physical_cores=psutil.cpu_count(False),
                memory_bytes=psutil.virtual_memory().total,
                available_bytes=psutil.virtual_memory().available,
                free_disk_bytes=shutil.disk_usage(ROOT).free, gpu_counters=gpu_counters(),
                linux=platform.platform(), python=sys.version, interpreter=sys.executable,
                gpu_pci=[l for l in command(['lspci', '-nn']).splitlines() if
                         'Display controller' in l or 'VGA compatible' in l],
                hip=command(['hipcc', '--version']).splitlines()[:2],
                rocminfo=[l.strip() for l in command(['rocminfo']).splitlines()
                          if 'gfx' in l or 'Marketing Name' in l][:10],
                dependencies={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()})


def probe_torch():
    snippet = """import torch,json
d='cuda' if torch.cuda.is_available() else 'cpu'
x=torch.arange(3,device=d,dtype=torch.float)
print(json.dumps(dict(torch=torch.__version__,hip=torch.version.hip,device=d,
  name=torch.cuda.get_device_name() if d!='cpu' else 'CPU',test=float(x@x),
  device_memory=torch.cuda.get_device_properties(0).total_memory if d!='cpu' else 0)))"""
    tests = []
    for py in dict.fromkeys([os.getenv('PORTRAIT_TORCH_PYTHON', '/usr/bin/python3'), sys.executable]):
        try:
            result = json.loads(command([py, '-c', snippet], 45).splitlines()[-1])
            tests.append(dict(python=py, **result))
            if result['device'] == 'cuda' and result['test'] == 5:
                break
        except (json.JSONDecodeError, IndexError):
            tests.append(dict(python=py, available=False))
    return tests


def blender_check(dev):
    snippet = f"""import bpy,json
s=bpy.context.scene
p=bpy.context.preferences.addons['cycles'].preferences
if '{dev}'=='HIP':
    p.compute_device_type='HIP'
    p.refresh_devices()
    assert any(d.type=='HIP' for d in p.devices)
    for d in p.devices: d.use=(d.type=='HIP')
s.render.engine='CYCLES'
s.cycles.device='{'GPU' if dev == 'HIP' else 'CPU'}'
s.cycles.samples=3
s.render.resolution_percentage=12
s.render.filepath={str(REPORT/('cycles-'+dev.lower()+'.png'))!r}
bpy.ops.render.render(write_still=True)
print('PROBE',json.dumps(dict(blender=bpy.app.version_string,cycles='{dev}',devices=[(d.name,d.type,d.use) for d in p.devices])))"""
    res = command([BLENDER, '-b', '-t', '6', '--factory-startup', '--python-exit-code', '1',
                   '--python-expr', snippet], timeout=150)
    (REPORT/f'probe_{dev}.log').write_text(res)
    for line in res.splitlines():
        if line.startswith('PROBE '):
            return json.loads(line[6:])
    return None


def main():
    env = probe_host()
    env['torch_probes'] = probe_torch()
    render = None if os.getenv('PORTRAIT_DEVICE',CONFIG['device']).upper() == 'CPU' else blender_check('HIP')
    env['render'] = render or blender_check('CPU')
    write(REPORT/'environment.json', env)
    if not env['render']:
        raise RuntimeError("Cycles render probe failed, see reports/probe_*.log")
    print(env['render'], env['torch_probes'], flush=True)


if __name__ == '__main__':
    main()
