"""Measure regional skin sensitivity before choosing effective microrelief."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import surface_response,microrelief
    source=WORK/read(WORK/'ocular.json')['best']
    parent=trial(source,'p61_response',surface_response.proposal,surface_response.criterion,
                 views='front bare_face skin eye left45'.split())
    if 'epidermis' in read(parent/'params.json')['material']:
        parent=trial(parent,'p62_furrows',microrelief.proposal,microrelief.criterion,
                     views='front skin bare_face left45'.split())
    write(WORK/'tissue.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
