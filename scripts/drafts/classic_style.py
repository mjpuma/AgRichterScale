"""Shared classic journal style for the draft figures: Times-metric serif, inward ticks."""
import matplotlib as mpl


def apply():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Liberation Serif', 'Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral'],
        'mathtext.fontset': 'stix',
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'axes.linewidth': 0.7,
        'axes.edgecolor': 'black',
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.minor.visible': False,
        'legend.frameon': False,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
    })
