"""Shared helpers for gridded (GRIB2) sources: download, decode, crop, colorize.

Outputs are kept small on purpose: a transparent PNG overlay in plain
lat/lon (EPSG:4326, ready for Leaflet/MapLibre image overlays) plus JSON
metadata and point values. Raw GRIB never gets committed.
"""

import csv
import gzip
import io
import json
import random
import tempfile
import time
import zlib
from datetime import timezone

import numpy as np
import requests
from PIL import Image

UA = {"User-Agent": "Benchmark-Bombogenesis data-ingest (github.com/Benchmark-Bombogenesis/data-ingest)"}

# Default region: Northeast US + southern Quebec/Maritimes edge.
DEFAULT_BBOX = {"west": -80.5, "south": 38.5, "east": -66.5, "north": 47.5}


# A source like nbm-snow makes thousands of range requests per run, so one dropped
# connection or slow TLS handshake from S3/NOMADS used to fail the whole run.
# Retry what is likely transient; anything else (404 for a file that isn't
# published yet, 403, ...) is raised at once, as callers rely on.
RETRIES = 3  # extra attempts after the first
RETRY_STATUS = {429, 500, 502, 503, 504}
# A connection dropped partway through the body ("Connection broken: IncompleteRead")
# comes out of requests as ChunkedEncodingError, not ConnectionError.
RETRY_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)


def http_get(url, headers=None, timeout=120):
    h = dict(UA)
    h.update(headers or {})
    for attempt in range(RETRIES + 1):
        try:
            r = requests.get(url, headers=h, timeout=timeout)
            if r.status_code not in RETRY_STATUS:
                r.raise_for_status()
                return r.content
            err = requests.HTTPError(f"{r.status_code} {r.reason} for {url}", response=r)
        except RETRY_ERRORS as e:
            err = e
        if attempt == RETRIES:
            raise err
        wait = 2 ** attempt + random.random()  # ~1s, 2s, 4s
        print(f"  retry {attempt + 1}/{RETRIES} in {wait:.0f}s: {type(err).__name__} for {url}")
        time.sleep(wait)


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


def get_grib(url, headers=None, timeout=120, tries=4, wait=8):
    """Download a GRIB2 file and decode it, fetching again if it arrives cut short.

    Files that are rewritten in place, like MRMS's *.latest.grib2.gz every 2
    minutes, are sometimes served half-written with HTTP 200: the download
    "succeeds" and the gzip or GRIB decode then fails. Waiting a few seconds
    for the rewrite to finish and fetching again fixes it.
    """
    for attempt in range(1, tries + 1):
        data = http_get(url, headers, timeout)
        try:
            return open_grib_bytes(data)
        except (EOFError, OSError, zlib.error, RuntimeError, ValueError) as e:
            if attempt == tries:
                raise RuntimeError(f"{url} still unreadable after {tries} downloads: {e}") from e
            print(f"  {url} unreadable ({type(e).__name__}: {e}, {len(data)} bytes); "
                  f"fetching again in {wait}s ({attempt}/{tries - 1})")
            time.sleep(wait)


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


def grid_json(field, lats, lons, scale, step=2, units=""):
    """Compact number grid for the bombogenesis map reader (same layout as ecmwf-aifs).

    The field is averaged over step x step blocks (NaNs ignored), stored as integers
    (real value = int / scale), row-major from the north edge, west to east. null = no data.
    """
    ny, nx = (field.shape[0] // step) * step, (field.shape[1] // step) * step
    f = field[:ny, :nx].reshape(ny // step, step, nx // step, step)
    with np.errstate(all="ignore"):
        f = np.nanmean(f, axis=(1, 3))
    la = lats[:ny].reshape(-1, step).mean(axis=1)
    lo = lons[:nx].reshape(-1, step).mean(axis=1)
    vals = np.round(f * scale)
    flat = [None if not np.isfinite(v) else int(v) for v in vals.ravel()]
    out = {
        "grid": {"north": round(float(la[0]), 4), "south": round(float(la[-1]), 4),
                 "west": round(float(lo[0]), 4), "east": round(float(lo[-1]), 4),
                 "dlat": round(float(la[0] - la[1]), 4), "dlon": round(float(lo[1] - lo[0]), 4),
                 "ny": len(la), "nx": len(lo), "order": "row-major, north row first, west to east"},
        "scale": scale, "units": units, "values": flat,
    }
    return (json.dumps(out, separators=(",", ":")) + "\n").encode()


def legend(stops, units):
    return {"units": units, "stops": [{"min": t, "color": c} for t, c in stops]}


def read_colortable(path):
    """noaa-rrfs color table -> [(from, to, r, g, b, a)], ascending."""
    with open(path, newline="") as f:
        rows = [(float(r["from_mph"]), float(r["to_mph"]), int(r["red"]), int(r["green"]),
                 int(r["blue"]), int(r["alpha"])) for r in csv.DictReader(f)]
    return sorted(rows)


def colortable_legend(table, units="mph"):
    return {"units": units, "stops": [
        {"min": lo, "max": hi, "color": f"#{r:02x}{gg:02x}{b:02x}", "alpha": a}
        for lo, hi, r, gg, b, a in table]}


def colorize_table(field, table):
    """RGBA image from the color table; values above the last bin use the top bin, NaN is clear."""
    rgba = np.zeros(field.shape + (4,), dtype=np.uint8)
    top = table[-1][1]
    for n, (lo, hi, r, gg, b, a) in enumerate(table):
        m = (field >= lo) & ((field < hi) | ((n == len(table) - 1) & (field >= top)))
        rgba[m] = (r, gg, b, a)
    return rgba
