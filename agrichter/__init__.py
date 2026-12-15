"""
AgRichter: A Python framework for analyzing agricultural production disruptions.

This package provides tools for creating Richter-scale measurements of agricultural
disruptions using SPAM 2020 data and historical event analysis.

Provenance: Python port (Oct 2025) of Michael J. Puma's original MATLAB AgRichter code; package renamed from
'agririchter' to 'agrichter' in Jan 2026. See PROVENANCE.md for the history of every module.
"""

__version__ = "1.0.0"
__author__ = "AgRichter Development Team"

from .core.config import Config

__all__ = ["Config"]