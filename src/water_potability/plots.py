"""Style and charts shared by the notebooks."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .data import FIGURES_DIR

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8b8b8"
INK, MUTED = "#191919", "#666666"
CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "Not potable", 1: "Potable"}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#d9d9d9", "axes.labelcolor": MUTED,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.axisbelow": True,
        "grid.color": "#ececec", "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png")


def dot_interval(ax, labels, center, low, high, highlight=(), fmt="{:.3f}"):
    """Dot + interval with a direct label; highlights the chosen items."""
    for i, (name, c, a, b) in enumerate(zip(labels, center, low, high)):
        color = BLUE if name in highlight else GRAY
        ax.plot([a, b], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(c, i, "o", ms=8, color=color, mec="white", mew=1.5)
        ax.annotate(fmt.format(c), (b, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.tick_params(length=0)
