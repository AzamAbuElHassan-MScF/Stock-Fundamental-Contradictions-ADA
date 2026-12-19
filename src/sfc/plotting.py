"""Figure style and saving, shared by all figures of the paper."""
import matplotlib.pyplot as plt

from . import config

BLACK, DARK, MID, LIGHT = "black", "#4d4d4d", "#8c8c8c", "#d9d9d9"


def set_style():
    """Sober academic style: serif font, black and grey, no titles inside figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.8, "axes.edgecolor": "black",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "legend.fontsize": 9,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save(name, show=True):
    """Save the current figure as PDF (for the paper) and PNG (for previews)."""
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.FIGURE_DIR / f"{name}.pdf")
    plt.savefig(config.FIGURE_DIR / f"{name}.png")
    if show:
        plt.show()
    plt.close()
