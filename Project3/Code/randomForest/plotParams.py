"""
Matplotlib rcParams for figures, adapted from Project2's plot_params.py
"""

import matplotlib.pyplot as plt
from cycler import cycler

COL_WIDTH = 259.48927 / 72.27     # our latex template column width in inches
FULL_WIDTH = 7.2                  # full-page width in inches
PAD_IN = 4 / 72

plt.rcParams.update({
    "figure.figsize": (COL_WIDTH, 0.72 * COL_WIDTH),
    "figure.dpi": 200,
    "savefig.dpi": 500,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": PAD_IN,
    "figure.constrained_layout.h_pad": PAD_IN,
    "savefig.format": "pdf",
    "pdf.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "figure.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.3, "ytick.minor.width": 0.3,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.labelpad": 2.0, "axes.titlepad": 4.0,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "0.85",
    "grid.linewidth": 0.4, "grid.alpha": 1.0,
    "legend.frameon": False,
    "legend.handlelength": 1.5, "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2,
    "patch.linewidth": 0.5,
    "axes.prop_cycle": cycler(color=["steelblue", "palevioletred", "yellowgreen",
                                    "goldenrod", "indianred", "mediumseagreen",
                                    "mediumpurple", "peru"])
})