"""One figure style for the whole paper (Times-like serif font, light grid, no top/right spines)."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from .paths import FIG  # noqa: E402


def apply_style(large=False):
    """Set the common style.  ``large=True`` uses slightly larger fonts (Figures 4, 5 and 6)."""
    b = 12.5 if large else 12.0
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": b, "axes.labelsize": b + 1, "axes.titlesize": b + 1,
        "legend.fontsize": 11 if large else 10.5, "xtick.labelsize": b - 1, "ytick.labelsize": b - 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2.0})


def save_fig(fig, name):
    """Save ``results/figures/<name>.pdf`` and a PNG preview in ``results/figures/png/``."""
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / "png" / f"{name}.png", dpi=110)
    plt.close(fig)
    print(f"saved figure: results/figures/{name}.pdf")
