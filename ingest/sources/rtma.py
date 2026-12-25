"""RTMA surface analysis (2.5 km CONUS), hourly.

Source: NOAA RTMA on AWS Open Data, s3://noaa-rtma-pds (public HTTPS).
Uses the .idx file to download only the fields needed (byte ranges), then
resamples from the NDFD Lambert grid to plain lat/lon and writes to
data/<source>/:

  <field>.png     transparent overlay per field (EPSG:4326)
  grid_<field>.json  the same field as a compact number grid (grid_step x res degrees)
  latest.json     analysis time, bounds, legends, min/max, point values

Options:
  fields   any of: temp, dewpoint, wind, gust, pressure, visibility
  bbox     {west, south, east, north}
  res      output resolution in degrees (native ~0.025)
  points   [{name, lat, lon}]
  lookback hours to walk back looking for the newest complete analysis
  colortable wind/gust color table (noaa-rrfs), relative to the repo root
"""

from datetime import timedelta
from pathlib import Path

import numpy as np

from . import _gridutil as g

BASE = "https://noaa-rtma-pds.s3.amazonaws.com"
ROOT = Path(__file__).resolve().parents[2]

# field -> (idx match, units, converter, color stops)
TEMP_STOPS = [(-30, "#e0c8ff"), (-20, "#a078dc"), (-10, "#6450c8"), (0, "#3c64dc"),
              (10, "#3c96f0"), (20, "#64c8f0"), (32, "#ffffff"), (40, "#96e696"),
              (50, "#3cb43c"), (60, "#f0f064"), (70, "#f0b432"), (80, "#f07832"),
              (90, "#dc3228"), (100, "#a01e1e")]
WIND_STOPS = [(0, "#e6f5ff"), (5, "#b4dcf5"), (10, "#78b4e6"), (15, "#3c8cd2"),
              (20, "#50b450"), (30, "#f0dc3c"), (40, "#f09632"), (50, "#dc3c28"),
              (60, "#b41e78"), (75, "#7800a0")]
VIS_STOPS = [(0, "#783c3c"), (0.25, "#b45050"), (1, "#dc8c50"), (3, "#e6c878"), (5, "#c8dcc8")]
PRES_STOPS = [(950, "#6e3cb4"), (970, "#3c64dc"), (990, "#3cb4dc"), (1000, "#64c864"),
              (1010, "#dcdc64"), (1020, "#f0a03c"), (1030, "#dc503c"), (1040, "#a01e1e")]

# Wind and gust are colored with the noaa-rrfs gust table (option `colortable`) instead.
TABLE_FIELDS = ("wind", "gust")

# integer scale for the grid_<field>.json files (value = int / scale)
GRID_SCALE = {"temp": 1, "dewpoint": 1, "wind": 1, "gust": 1, "pressure": 10, "visibility": 10}

FIELDS = {
    "temp":       (":TMP:2 m above ground:", "°F",  lambda k: (k - 273.15) * 9 / 5 + 32, TEMP_STOPS),
    "dewpoint":   (":DPT:2 m above ground:", "°F",  lambda k: (k - 273.15) * 9 / 5 + 32, TEMP_STOPS),
    "wind":       (":WIND:10 m above ground:", "mph", lambda m: m * 2.23694, WIND_STOPS),
    "gust":       (":GUST:10 m above ground:", "mph", lambda m: m * 2.23694, WIND_STOPS),
    # Station pressure (terrain-following), not sea-level; useful for trends.
    "pressure":   (":PRES:surface:", "hPa", lambda p: p / 100.0, PRES_STOPS),
    "visibility": (":VIS:surface:", "mi",  lambda m: m / 1609.34, VIS_STOPS),
}


def fetch(ctx):
    o = ctx.options
    fields = o.get("fields", ["temp", "dewpoint", "wind", "gust"])
    bbox = o.get("bbox", g.DEFAULT_BBOX)
    res = float(o.get("res", 0.025))
    lats, lons = g.target_grid(bbox, res)

    url, idx = _find_latest(ctx.run_time, int(o.get("lookback", 4)))
    ranges = _byte_ranges(idx, [FIELDS[f][0] for f in fields])

    out = {
        "source": "NOAA RTMA 2.5 km (noaa-rtma-pds)",
        "bounds": bbox,
        "resolution_deg": res,
        "fetched": g.iso(ctx.run_time.replace(tzinfo=None)),
        "fields": {},
    }
    table = g.read_colortable(ROOT / o.get("colortable", "config/colortable_gust_mph.csv"))
    lookup = None
    for f in fields:
        start, end = ranges[FIELDS[f][0]]
        rng = f"bytes={start}-" + ("" if end is None else str(end - 1))
        msg, vals = g.open_grib_bytes(g.http_get(url, {"Range": rng}))[0]
        if lookup is None:
            lookup = _lambert_lookup(msg, lats, lons, vals.shape)
            out["analysis_time"] = g.iso(msg.validDate)
        _, units, conv, stops = FIELDS[f]
        field = conv(_apply(lookup, vals))
        if f in TABLE_FIELDS:
            rgba, leg = g.colorize_table(field, table), g.colortable_legend(table, units)
        else:
            rgba, leg = g.colorize(field, stops, below_transparent=False), g.legend(stops, units)
        ctx.save_bytes(f"{f}.png", g.png_bytes(rgba))
        # number grid for map readers that colour the data themselves
        ctx.save_bytes(f"grid_{f}.json", g.grid_json(field, lats, lons, GRID_SCALE.get(f, 10), int(o.get("grid_step", 2)), units))
        fin = np.isfinite(field)
        out["fields"][f] = {
            "units": units,
            "image": f"{f}.png",
            "grid": f"grid_{f}.json",
            "min": round(float(np.nanmin(field)), 1) if fin.any() else None,
            "max": round(float(np.nanmax(field)), 1) if fin.any() else None,
            "legend": leg,
            "points": g.sample_points(o.get("points"), lats, lons, field, 1),
        }
    ctx.save_json("latest.json", out)


def _find_latest(now, lookback):
    t = now.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    for h in range(lookback + 1):
        c = t - timedelta(hours=h)
        url = f"{BASE}/rtma2p5.{c:%Y%m%d}/rtma2p5.t{c:%H}z.2dvaranl_ndfd.grb2_wexp"
        try:
            idx = g.http_get(url + ".idx", timeout=30).decode()
        except Exception:
            continue
        if ":TMP:2 m above ground:" in idx:
            return url, idx
    raise RuntimeError(f"no RTMA analysis found in the last {lookback} hours")


def _byte_ranges(idx, wanted):
    lines = [l.split(":") for l in idx.strip().splitlines()]
    offsets = [int(l[1]) for l in lines]
    found = {}
    for n, l in enumerate(lines):
        line = ":" + ":".join(l[3:])
        for w in wanted:
            if w in line and w not in found:
                found[w] = (offsets[n], offsets[n + 1] if n + 1 < len(offsets) else None)
    missing = [w for w in wanted if w not in found]
    if missing:
        raise RuntimeError(f"RTMA file lacks {missing}")
    return found


def _lambert_lookup(msg, lats, lons, shape):
    """Indices into the Lambert grid for each target lat/lon cell (nearest)."""
    from pyproj import Proj

    proj = Proj(msg.projparams)
    lon1 = msg.longitudeOfFirstGridPointInDegrees
    lon1 = lon1 - 360 if lon1 > 180 else lon1
    x0, y0 = proj(lon1, msg.latitudeOfFirstGridPointInDegrees)
    dx, dy = msg.DxInMetres, msg.DyInMetres
    LON, LAT = np.meshgrid(lons, lats)
    x, y = proj(LON, LAT)
    j = np.rint((x - x0) / dx).astype(int)
    i = np.rint((y - y0) / dy).astype(int)   # NDFD grid scans south→north
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    return np.clip(i, 0, shape[0] - 1), np.clip(j, 0, shape[1] - 1), ok


def _apply(lookup, vals):
    i, j, ok = lookup
    return np.where(ok, vals[i, j], np.nan)
