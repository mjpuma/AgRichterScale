"""Shared journal style for the manuscript figures (Figs 1-4 of December 2026).

Arial/Helvetica-metric sans serif, as Nature and PNAS request, with large text so that the figures stay
legible when printed at column width, inward ticks on all four sides and no legend frames. Explanations go in
the captions, not in the figures (Michael's request, 2026-12-14).

Provenance: written in the Nov-Dec 2026 audit as scripts/drafts/classic_style.py; moved into the package in
the 2026-12-15 code cleanup. Call ``apply()`` after any ``mpl.rcParams.update(mpl.rcParamsDefault)`` reset.
"""
import matplotlib as mpl


def apply():
    """Update matplotlib rcParams in place with the journal style (no return value)."""
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        # Liberation Sans and Nimbus Sans have Arial/Helvetica metrics and are used where Arial is missing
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
        # Keep text as text in SVG and embed TrueType (Type 42) fonts in PDF, as journals require
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
    })
