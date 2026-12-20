"""Install the jointly selected color and curve widths and read the actual values back."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_lower_tuft import entry


if __name__=='__main__':
    entry('tuft_tone')
