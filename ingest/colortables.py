"""Colour tables from the Benchmark-Bombogenesis color-tables repo.

config/color-tables.json is a copy of that repo's dist/color-tables.json (refresh it with
`python tools/update_color_tables.py`). color-tables is private, so the scheduled workflow
in this public repo reads the copy instead of installing the package.

    from ingest import colortables
    colortables.legend("wpc_snow_in")   # {units, kind, below, above, stops: [{min, max?, color, opacity}]}
"""

import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "config" / "color-tables.json"
# what a map reader needs to draw a table; the rest of each entry is bookkeeping
LEGEND_KEYS = ("units", "kind", "below", "above", "stops", "ranges")


@lru_cache(maxsize=None)
def _all():
    return json.loads(PATH.read_text(encoding="utf-8"))


def version():
    return _all().get("version")


def legend(name):
    """One table in the legend shape the bombogenesis map reads, plus its name."""
    tables = _all()["tables"]
    if name not in tables:
        raise KeyError(f"no colour table {name!r} in {PATH.name}; have: {', '.join(sorted(tables))}")
    t = tables[name]
    return {"table": name, **{k: t[k] for k in LEGEND_KEYS if k in t}}
