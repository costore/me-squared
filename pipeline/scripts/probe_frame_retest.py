"""Apply the tested inclination and rigid emitter transforms only in the reference scene."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_relay import prepare

if __name__=='__main__':
    operation,dst=sys.argv[sys.argv.index('--')+1:]
    if operation!='prepare':
        raise ValueError('Unknown recheck action')
    prepare(Path(dst).resolve(),'frame_retest')
