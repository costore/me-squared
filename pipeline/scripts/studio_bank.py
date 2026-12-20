"""Optional reproducible, isolated preview of studio catchlights from a published edit file."""
import sys
from pathlib import Path
from .common import ROOT,read
from .portraits import run


if __name__=='__main__':
    source=Path(sys.argv[1]).resolve()
    run(source,source.parent/'bank',read(ROOT/'configs/window-bank.json'))
