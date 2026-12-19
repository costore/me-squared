"""Qualify cross-domain measurements on known non-rigid deformations of the original photo."""
from .common import read,write,CP,REPORT,digest
from .feedback import WORK
from .correspondence import report
import os

DEST=CP/'20_correspondence'


def choose(results):
    valid=[key for key,d in results.items() if d['compatible']]
    return min(valid,key=lambda key:results[key]['control']['paired']['error_median']) if valid else None


def main():
    source=WORK/read(WORK/'recovered_room.json')['best']
    prefer=os.getenv('PORTRAIT_DEVICE') or read(REPORT/'environment.json')['render']['cycles']
    versions={}
    for variant in ['small','large']:
        root=DEST/'active'/variant
        result=root/'validation.json'
        if not result.exists():
            try:
                report(source,root,prefer,variant)
            except (RuntimeError,OSError,ValueError) as exc:
                write(result,dict(parent=source.name,reference=digest(source/'matched.png'),compatible=False,
                                  fallback='Use direct lip edge measurements',reason=str(exc)))
        entry=read(result)
        if entry['reference']!=digest(source/'matched.png'):
            raise ValueError('Wrong input pair for flow calibration')
        versions[variant]=entry
    selected=choose(versions)
    result=dict(parent=source.name,selected=selected,compatible=selected is not None,versions=versions)
    if not selected:
        result.update(reason='No checkpoint passed paired, non-affine calibration or inference failed.',
                      fallback='Use cross-sections of the lip contact with smooth robust interpolation.')
    print('RAFT study',selected or result['fallback'],flush=True)
    write(DEST/'validation.json',result)


if __name__=='__main__':
    main()
