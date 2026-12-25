"""Shared helpers for gridded (GRIB2) sources: download, decode, crop, colorize.

Outputs are kept small on purpose: a transparent PNG overlay in plain
lat/lon (EPSG:4326, ready for Leaflet/MapLibre image overlays) plus JSON
metadata and point values. Raw GRIB never gets committed.
"""

import gzip
import io
import tempfile
from datetime import timezone

import numpy as np
import requests
from PIL import Image

UA = {"User-Agent": "Benchmark-Bombogenesis data-ingest (github.com/Benchmark-Bombogenesis/data-ingest)"}

# Default region: Northeast US + southern Quebec/Maritimes edge.
DEFAULT_BBOX = {"west": -80.5, "south": 38.5, "east": -66.5, "north": 47.5}


def http_get(url, headers=None, timeout=120):
    h = dict(UA)
    h.update(headers or {})
    r = requests.get(url, headers=h, timeout=timeout)
    r.raise_for_status()
    return r.content


def open_grib_bytes(data: bytes):
    """Return a list of pygrib messages from GRIB2 bytes (gzip handled)."""
    import pygrib  # imported lazily so other sources don't need it

    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    with tempfile.NamedTemporaryFile(suffix=".grib2") as f:
        f.write(data)
        f.flush()
        grbs = pygrib.open(f.name)
        msgs = [(m, np.ma.filled(m.values.astype("float32"), np.nan)) for m in grbs]
        grbs.close()
    return msgs


def iso(dt):
    return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def target_grid(bbox, res):
    """Regular lat/lon grid covering bbox; rows run north→south (image order)."""
    lons = np.arange(bbox["west"] + res / 2, bbox["east"], res)
    lats = np.arange(bbox["north"] - res / 2, bbox["south"], -res)
    return lats, lons


def colorize(field, stops, below_transparent=True):
    """Map a 2-D array to RGBA using stepped color stops [(threshold, '#rrggbb'), ...].

    Cells below the first threshold (or NaN) are transparent.
    """
    h, w = field.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for i, (thr, color) in enumerate(stops):
        nxt = stops[i + 1][0] if i + 1 < len(stops) else np.inf
        m = (field >= thr) & (field < nxt)
        rgba[m] = _hex(color) + (220,)
    if not below_transparent:
        m = np.isfinite(field) & (field < stops[0][0])
        rgba[m] = _hex(stops[0][1]) + (220,)
    return rgba


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def png_bytes(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def sample_points(points, lats, lons, field, ndigits=2):
    """Nearest-cell values for [{'name','lat','lon'}] on a regular target grid."""
    out = []
    res = abs(lons[1] - lons[0])
    for p in points or []:
        j = int(round((p["lon"] - lons[0]) / res))
        i = int(round((lats[0] - p["lat"]) / res))
        val = None
        if 0 <= i < len(lats) and 0 <= j < len(lons):
            v = field[i, j]
            val = None if not np.isfinite(v) else round(float(v), ndigits)
        out.append({**p, "value": val})
    return out


def legend(stops, units):
    return {"units": units, "stops": [{"min": t, "color": c} for t, c in stops]}
