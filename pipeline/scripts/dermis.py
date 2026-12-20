"""Validate a measured local, multichannel skin response against an extra pair of Cycles exposures."""
from .common import read,write
from .feedback import WORK
from .polish import trial
from . import spatial_pbr


def main():
    source=WORK/read(WORK/'contour_fit.json')['best']
    param=read(source/'params.json')
    parent=source
    skipped=[]
    if param['material'].get('epidermis'):
        try:
            parent=trial(source,'p75_spatial',spatial_pbr.proposal,spatial_pbr.criterion,
                         views='front bare_face skin eye left45'.split())
        except spatial_pbr.DifferentialFailure as e:
            stage=WORK/'p75_spatial'
            rejected=WORK/'rejected/spatial'
            rejected.mkdir(exist_ok=True,parents=True)
            key=0
            while (rejected/str(key)).exists():
                key+=1
            stage.rename(rejected/str(key))
            skipped.append(str(e))
    else:
        skipped.append('No calibrated coat at this checkpoint')
    write(WORK/'dermis.json',dict(initial=source.name,best=parent.name,skipped=skipped))


if __name__=='__main__':
    main()
