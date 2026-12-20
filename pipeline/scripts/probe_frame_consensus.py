"""Install the same physical projector transform used by the three calibration seeds."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_relay import prepare

if __name__=='__main__':
    action,destination=sys.argv[sys.argv.index('--')+1:]
    if action!='prepare':
        raise ValueError('Expected a native frame fit')
    prepare(Path(destination).resolve(),'frame_consensus')
