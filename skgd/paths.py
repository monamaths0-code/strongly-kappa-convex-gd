"""Output folders.  Every script writes only into ``results/``."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"      # figures of the paper (PDF) and previews (PNG)
TAB = RESULTS / "tables"       # LaTeX table bodies, ready for \input
DATA = RESULTS / "data"        # CSV, JSON and NPZ files with all computed numbers
LOG = RESULTS / "logs"         # console output of each run

for _d in (FIG, FIG / "png", TAB, DATA, LOG):
    _d.mkdir(parents=True, exist_ok=True)
