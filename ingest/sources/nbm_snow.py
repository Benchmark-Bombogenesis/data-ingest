"""NOAA National Blend of Models (NBM) snowfall percentiles and probabilities, data only.

Source: NBM on AWS Open Data, s3://noaa-nbm-grib2-pds (public HTTPS), core CONUS files.
The 01/07/13/19z runs carry probabilistic snowfall (ASNOW) for 1, 6, 24, 48 and 72 hour
windows. For each window the files hold 15 percentiles (1, 5, 10, 20, 25, 30, 40, 50, 60,
70, 75, 80, 90, 95, 99) and 8 to 11 exceedance probabilities (0.1" up to 48", depending on
the window length). Every one of those messages is read for the windows in `durations`
(byte ranges from each file's .idx), resampled from the NDFD Lambert grid to a plain
lat/lon grid over `region` (nearest 2.5 km cell), and written in the layout described in _snow.py:

  latest.json               catalog of windows, grid and legends
  snow_<DD>h_f<EEE>.json    one window: all percentiles (in) and probabilities (%)

NBM windows end at the run hour minus 1 plus a multiple of the window (e.g. 24 h windows
ending at f023, f029 ... of the 01z run), so `start_hour` can be -1. Windows run to about
f125 (1 h windows to f048). Colours: see _snow.py (color-tables repo).

Options:
  runs          run hours (UTC) to use (only 01/07/13/19z carry the 24-72 h windows)
  region        {south, north, west, east}
  res           output grid spacing in degrees
  durations     window lengths in hours to save (any of 1, 6, 24, 48, 72)
  max_hour      last forecast hour to look at; the run counts as complete when it is posted
  lookback_runs how many listed runs to walk back looking for a complete one
"""

import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _gridutil as g
from . import _snow
from .nbm import _get, _idx, _lines
from .rtma import _lambert_lookup, _apply

UTC = dt.timezone.utc

DEFAULTS = {
    "runs": [1, 7, 13, 19],
    "region": {"south": 39.5, "north": 48.5, "west": -78.0, "east": -65.0},
    "res": 0.025,
    "durations": [1, 6, 24, 48, 72],
    "max_hour": 125,
    "lookback_runs": 3,
    "connections": 8,
}

# ":ASNOW:surface:23-47 hour acc@(fcst,dt=24 hour),missing=0:50% level"
# ":ASNOW:surface:23-47 hour acc fcst:prob >0.0254:prob fcst 255/255"
WINDOW_RE = re.compile(r":ASNOW:surface:(-?\d+)-(\d+) hour acc[ @]")
PCT_RE = re.compile(r":(\d+)% level(?::|$)")
PROB_RE = re.compile(r":prob >([0-9.]+):")


def parse(line):
    """(start, end, kind, value) for an ASNOW percentile / probability line, else None.

    kind "pct": value is the percentile; kind "prob": value is the threshold in inches.
    """
    m = WINDOW_RE.match(line)
    if not m:
        return None
    start, end = int(m.group(1)), int(m.group(2))
    p = PCT_RE.search(line)
    if p:
        return start, end, "pct", int(p.group(1))
    q = PROB_RE.search(line)
    if q:
        return start, end, "prob", round(float(q.group(1)) * _snow.M_TO_IN, 1)
    return None


def find_run(now, runs, max_hour, lookback):
    t = now.replace(minute=0, second=0, microsecond=0)
    seen = 0
    for back in range(0, 49):
        c = t - dt.timedelta(hours=back)
        if c.hour not in runs:
            continue
        idx = _idx(c, max_hour)
        if idx and ":ASNOW:" in idx:
            return c
        seen += 1
        if seen > lookback:
            break
    return None


def fetch(ctx):
    o = {**DEFAULTS, **(ctx.options or {})}
    region = {**DEFAULTS["region"], **(o.get("region") or {})}
    runs = [int(r) for r in o["runs"]]
    durations = {int(d) for d in o["durations"]}
    max_hour = int(o["max_hour"])
    now = ctx.run_time if ctx.run_time.tzinfo else ctx.run_time.replace(tzinfo=UTC)
    run = find_run(now.astimezone(UTC).replace(tzinfo=None), runs, max_hour, int(o["lookback_runs"]))
    if run is None:
        raise RuntimeError(f"no NBM run among {runs}z with f{max_hour:03d} posted in the last "
                           f"{o['lookback_runs']} runs")
    run_iso = _snow.iso(run)
    latest = ctx.out_dir / "latest.json"
    if latest.exists():
        try:
            saved = json.loads(latest.read_text())
            # a changed `res` writes the same run again on the new grid
            if saved.get("run") == run_iso and saved.get("grid", {}).get("dlat") == float(o["res"]):
                print(f"  {run_iso} already saved - nothing to do")
                return
        except ValueError:
            pass
    print(f"  NBM run {run_iso}")

    with ThreadPoolExecutor(int(o["connections"])) as ex:
        idxs = dict(zip(range(1, max_hour + 1), ex.map(lambda h: _idx(run, h), range(1, max_hour + 1))))

    # every percentile / probability message of a wanted window, from the file whose hour is
    # the window's end (later files repeat some earlier windows; those copies are skipped)
    jobs, seen = [], set()
    for h, idx in idxs.items():
        if not idx:
            continue
        for line, a, b in _lines(idx):
            p = parse(line)
            if not p or p[1] != h or (p[1] - p[0]) not in durations or p in seen:
                continue
            seen.add(p)
            jobs.append((p, h, (a, b)))
    if not jobs:
        raise RuntimeError("NBM run has no snowfall percentile or probability messages")
    n_win = len({(s, e) for (s, e, _, _), _, _ in jobs})
    print(f"  {len(jobs)} snowfall percentile/probability fields in {n_win} windows")

    res = float(o["res"])
    lats, lons = g.target_grid(region, res)
    lookup = None

    def work(job):
        nonlocal lookup
        (start, end, kind, val), h, rng = job
        msg, vals = _get(run, h, rng)
        lk = lookup or _lambert_lookup(msg, lats, lons, vals.shape)
        lookup = lk
        v = _apply(lk, vals)
        if kind == "pct":
            v = np.maximum(v, 0) * _snow.M_TO_IN          # metres -> inches
        else:
            v = np.clip(v, 0, 100)                         # already percent
        return job[0], v

    with ThreadPoolExecutor(int(o["connections"])) as ex:
        results = list(ex.map(work, jobs))

    windows = {}
    for (start, end, kind, val), v in results:
        w = windows.setdefault((start, end), {"pct": {}, "prob": {}})
        w[kind][val] = v

    grid = _snow.grid_meta(lats, lons, res)
    head = _snow.header("NOAA National Blend of Models (NBM) 2.5 km",
                        "NOAA/NWS National Blend of Models", run, grid)
    catalog = []
    for (start, end), w in sorted(windows.items()):
        catalog.append(_snow.write_window(ctx, head, run, start, end, w["pct"], w["prob"]))
    path = _snow.write_catalog(ctx, head, catalog)
    total = sum((ctx.out_dir / c["file"]).stat().st_size for c in catalog if (ctx.out_dir / c["file"]).exists())
    print(f"  wrote {path.name} + {len(catalog)} window files "
          f"({grid['ny']}x{grid['nx']} grid, {total / 1e6:.1f} MB)")
