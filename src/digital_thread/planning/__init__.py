"""Path planning (notebook 02): mandrel and winding definition -> robot program."""

from digital_thread.planning import analysis, surface
from digital_thread.planning.analysis import CLASSES, MandrelAnalysis, analyse
from digital_thread.planning.surface import Surface, build_surface


def summary(result) -> str:
    """On-screen text of a Surface (P1) or a MandrelAnalysis (P2)."""
    if isinstance(result, MandrelAnalysis):
        return analysis.summary(result)
    return surface.summary(result)


__all__ = [
    "CLASSES",
    "MandrelAnalysis",
    "Surface",
    "analyse",
    "build_surface",
    "summary",
]
