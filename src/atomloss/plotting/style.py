"""Opt-in paper style. Importing this module changes nothing; matplotlib is imported on use.

The paper figures use the ``science`` + ``no-latex`` styles of SciencePlots (when installed;
otherwise an equivalent built-in set of rc values) with a serif Times-like font (Times New Roman
when available, else the STIX fonts shipped with matplotlib) and larger type::

    from atomloss.plotting import style
    with style.paper_style():          # temporarily, e.g. around building and saving a figure
        fig = qp.threshold_vs_composition(ds)
        fig.savefig("thr.pdf")
    style.use_paper()                  # or globally (notebooks)
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any, Final, cast

__all__ = ["PAPER_RC", "has_scienceplots", "paper_rc", "paper_style", "use_paper"]

# Applied on top of the SciencePlots styles (or the fallback below).
PAPER_RC: Final[dict[str, Any]] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "legend.fontsize": 11,
    "figure.figsize": (6.0, 4.8),
    "lines.linewidth": 1.5,
    "lines.markersize": 6.0,
    "errorbar.capsize": 3.0,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType: editable text in the PDF
    "ps.fonttype": 42,
}
# The parts of SciencePlots' ``science`` + ``no-latex`` that matter, for when it is missing.
_SCIENCE_FALLBACK: Final[dict[str, Any]] = {
    "axes.formatter.use_mathtext": True,
    "legend.frameon": False,
    "savefig.pad_inches": 0.05,
    "text.usetex": False,
    "xtick.direction": "in",
    "xtick.top": True,
    "xtick.minor.visible": True,
    "xtick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.direction": "in",
    "ytick.right": True,
    "ytick.minor.visible": True,
    "ytick.major.size": 3.0,
    "ytick.minor.size": 1.5,
}


def has_scienceplots() -> bool:
    """True when SciencePlots is importable (it registers its styles with matplotlib)."""
    import warnings

    try:
        with warnings.catch_warnings():  # it uses matplotlib helpers deprecated in 3.11
            warnings.simplefilter("ignore", DeprecationWarning)
            import scienceplots  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError:
        return False
    return True


def paper_rc() -> dict[str, Any]:
    """rc values of the paper style."""
    import matplotlib.style

    rc: dict[str, Any] = {}
    if has_scienceplots() and {"science", "no-latex"} <= set(matplotlib.style.library):
        for name in ("science", "no-latex"):
            rc.update(dict(matplotlib.style.library[name]))
    else:
        rc.update(_SCIENCE_FALLBACK)
    rc.pop("axes.prop_cycle", None)  # colours are set per decoder, never by the cycle
    rc.update(PAPER_RC)
    return rc


@contextlib.contextmanager
def paper_style() -> Iterator[None]:
    """Context manager applying the paper style to figures built (and saved) inside it."""
    import matplotlib

    with matplotlib.rc_context(cast(Any, paper_rc())):
        yield


def use_paper() -> None:
    """Apply the paper style globally (``matplotlib.rcParams``)."""
    import matplotlib

    matplotlib.rcParams.update(cast(Any, paper_rc()))
