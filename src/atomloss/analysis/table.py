"""Result rows as text tables and as CSV / TOML / JSON files.

Every analysis result has ``row() -> dict``; a list of rows is printed with :func:`format_table`
(columns constant over all rows move to a header line, ``x`` and ``x_se`` print as ``x ± se``)
or written with :func:`write_rows` (format from the suffix).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from atomloss.util.atomic import write_text_atomic

__all__ = ["format_table", "format_value", "plain", "write_rows"]


def plain(value: Any) -> Any:
    """JSON/TOML-friendly value: tuples -> lists, numpy scalars -> Python numbers."""
    if isinstance(value, tuple | list):
        return [plain(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, str | bytes):
        return item()
    return value


def _columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    cols: dict[str, None] = {}
    for row in rows:
        cols.update(dict.fromkeys(row))
    return list(cols)


def write_rows(path: str | os.PathLike[str], rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows to ``.csv``, ``.toml`` (``[[rows]]`` tables, None omitted) or ``.json`` (a list
    of objects, nan as null), atomically."""
    from atomloss.analysis.dataset import csv_value

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        import csv
        import io

        buf = io.StringIO()
        cols = _columns(rows)
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(cols)
        for row in rows:
            writer.writerow([csv_value(plain(row.get(c))) for c in cols])
        text = buf.getvalue()
    elif suffix == ".toml":
        import tomli_w

        clean = [{k: plain(v) for k, v in row.items() if v is not None} for row in rows]
        text = tomli_w.dumps({"rows": clean})
    elif suffix == ".json":

        def finite(v: Any) -> Any:
            if isinstance(v, float) and not math.isfinite(v):
                return None
            if isinstance(v, list):
                return [finite(x) for x in v]
            return v

        clean = [{k: finite(plain(v)) for k, v in row.items()} for row in rows]
        text = json.dumps(clean, indent=1, allow_nan=False) + "\n"
    else:
        raise ValueError(f"unsupported output format {path.suffix!r}; use .csv, .toml or .json")
    write_text_atomic(path, text)


def format_value(value: Any, digits: int = 4) -> str:
    """Compact text of one cell."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.{digits}g}"
    if isinstance(value, tuple | list):
        return ",".join(format_value(v, digits) for v in value)
    return str(value)


def _pm(value: Any, se: Any) -> str:
    if not isinstance(value, float | int) or math.isnan(value):
        return format_value(value)
    if not isinstance(se, float | int) or not math.isfinite(se) or se <= 0:
        return format_value(float(value), 5)
    decimals = max(0, 1 - math.floor(math.log10(se)))
    if abs(value) >= 1e5 or decimals > 8:
        return f"{value:.3e} ± {se:.1e}"
    return f"{value:.{decimals}f} ± {se:.{decimals}f}"


def format_table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
    *,
    keep: Sequence[str] = (),
    drop_if_unique: Sequence[str] = ("series", "setup"),
) -> str:
    """Text table of ``rows``.

    ``columns`` (default: all) may name ``"x±"`` to print ``x`` with ``x_se``. Columns whose value
    is the same in every row (except those in ``keep``) are printed once above the table;
    ``drop_if_unique`` columns are left out when the other columns already tell the rows apart.
    """
    if not rows:
        return "(no rows)"
    cols = list(dict.fromkeys(columns)) if columns is not None else _columns(rows)
    base = {c: c[:-1] if c.endswith("±") else c for c in cols}
    constant: dict[str, Any] = {}
    shown: list[str] = []
    for c in cols:
        values = {repr(row.get(base[c])) for row in rows}
        if len(rows) > 1 and len(values) == 1 and c not in keep and not c.endswith("±"):
            value = rows[0].get(c)
            if value not in (None, "", ()):
                constant[c] = value
        else:
            shown.append(c)
    optional = [c for c in shown if c in drop_if_unique]
    if optional:
        rest = [c for c in shown if c not in optional]
        idents = {tuple(repr(row.get(base[c])) for c in rest) for row in rows}
        if len(idents) == len(rows):
            shown = rest
    cells = []
    for row in rows:
        line = []
        for c in shown:
            if c.endswith("±"):
                line.append(_pm(row.get(base[c]), row.get(f"{base[c]}_se")))
            else:
                line.append(format_value(row.get(c)))
        cells.append(line)
    headers = [base[c] for c in shown]
    widths = [max(len(h), *(len(line[i]) for line in cells)) for i, h in enumerate(headers)]
    numeric = [all(_numeric_cell(line[i]) for line in cells) for i in range(len(headers))]

    def fmt(line: Sequence[str]) -> str:
        parts = [
            s.rjust(w) if num else s.ljust(w)
            for s, w, num in zip(line, widths, numeric, strict=True)
        ]
        return "  ".join(parts).rstrip()

    out = []
    if constant:
        out.append("  ".join(f"{k}={format_value(v)}" for k, v in constant.items()))
    out.append(fmt(headers))
    out.append(fmt(["-" * w for w in widths]))
    out.extend(fmt(line) for line in cells)
    return "\n".join(out)


def _numeric_cell(text: str) -> bool:
    head = text.split(" ± ")[0]
    try:
        float(head)
    except ValueError:
        return text in ("-", "nan")
    return True
