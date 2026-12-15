"""Shared journal style for the draft figures: Arial/Helvetica-metric sans, as Nature and PNAS request."""
import matplotlib as mpl


def apply():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
        'font.size': 15,
        'axes.titlesize': 18,
        'axes.labelsize': 15,
        'xtick.labelsize': 14, 'ytick.labelsize': 14,
        'axes.linewidth': 1.0,
        'axes.edgecolor': 'black',
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
        'xtick.minor.visible': False,
        'legend.frameon': False,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
    })
