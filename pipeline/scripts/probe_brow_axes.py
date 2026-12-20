"""Use the verified radius-only installer for the dual-scale calibration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_brow_inverse import prepare

if __name__=='__main__':
    op,where=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Only fitted eyebrow radius installation is supported')
    prepare(Path(where).resolve(),'brow_axes')
