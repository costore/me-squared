"""Install the UV-protected skin calibration without changing the lens or lighting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_pigment_delta import prepare

if __name__=='__main__':
    action,dst=sys.argv[sys.argv.index('--')+1:]
    if action!='prepare':
        raise ValueError('Expected optically registered skin')
    prepare(Path(dst).resolve(),'lid_pigment')
