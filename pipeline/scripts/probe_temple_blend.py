"""Read the new temporal guide positions and radii back from the assembled scene."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_temple_taper import entry


if __name__=='__main__':
    entry('temple_blend')
