"""Rear control under identical Cycles studio lights and framing."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import studio,scene


if __name__=='__main__':
    studio.install()
    scene.device()
    scene.quality(10,.028)
    studio.select('back',1000)
    target=Path(sys.argv[sys.argv.index('--')+1])
    tmp=target.with_suffix('.partial.png')
    scene.render(tmp)
    tmp.replace(target)
