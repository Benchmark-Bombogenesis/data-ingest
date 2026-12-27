"""NOAA National Blend of Models (NBM), CONUS 2.5 km, data only.

Source: NBM on AWS Open Data, s3://noaa-nbm-grib2-pds (public HTTPS).
Only the needed fields are downloaded (byte ranges from each file's .idx), resampled
from the NDFD Lambert grid to a plain lat/lon grid over the region (nearest 2.5 km cell),
and written as one file per output step plus a catalog, so a page loads only the step
it shows:

  latest.json        run, grid, fields (units, scale) and steps: [{hour, valid, file,
                     fields: [names this step has]}]
  step_f<HHH>.json   one step: {run, hour, valid, grid, <field>: [ints]} (divide by scale)

The step files are named by forecast hour and overwritten each run; each carries its
`run`, so a reader can tell a file from a newer run than its latest.json.

Runs: only the runs listed in `runs` are used (default 01/07/13/19z). The newest
listed run that is fully posted is taken; nothing is written if it was saved already.

Output steps: every `step_hours` while the run has the full field set, then
precipitation-only steps every `coarse_step_hours` out to the last hourly
precipitation file, so 48 h, 72 h and longer totals are available. Precipitation
totals are summed from the hourly amounts. A field a run doesn't have at an hour is
written as null.

Options:
  runs          run hours (UTC) to use
  region        {south, north, west, east}
  res           output grid spacing in degrees
  step_hours    spacing of output steps up to `fine_until` h, then `coarse_step_hours`
  max_hour      last forecast hour to look for
  lookback_runs how many listed runs to walk back looking for a complete one
"""

import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _gridutil as g
from .rtma import _lambert_lookup, _apply

BASE = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
UTC = dt.timezone.utc

DEFAULTS = {
    "runs": [1, 7, 13, 19],
    "region": {"south": 39.5, "north": 48.5, "west": -78.0, "east": -65.0},
    "res": 0.05,
    "step_hours": 3,
    "fine_until": 48,
    "coarse_step_hours": 6,
    "max_hour": 264,
    "lookback_runs": 3,
    "connections": 8,
}

# instantaneous fields read at each output step: key -> idx match
INST = {
    "t2m":    ":TMP:2 m above ground:{h} hour fcst:",
    "td2m":   ":DPT:2 m above ground:{h} hour fcst:",
    "wind10": ":WIND:10 m above ground:{h} hour fcst:",
    "wdir10": ":WDIR:10 m above ground:{h} hour fcst:",
    "gust10": ":GUST:10 m above ground:{h} hour fcst:",
    "tcc":    ":TCDC:surface:{h} hour fcst:",
    "vis":    ":VIS:surface:{h} hour fcst:",
}
# accumulations (ending at each file's hour); the exact window is read from the idx
ACC = {"apcp": ":APCP:surface:", "asnow": ":ASNOW:surface:"}

OUT_FIELDS = {
    "t2m":        ("F", 1, "2 m temperature"),
    "td2m":       ("F", 1, "2 m dew point"),
    "wind10":     ("mph", 1, "10 m wind speed"),
    "wdir10":     ("deg", 1, "10 m wind direction (from)"),
    "gust10":     ("mph", 1, "10 m wind gust"),
    "vis":        ("mi", 10, "Visibility"),
    "tcc":        ("%", 1, "Total cloud cover"),
    "qpf6":       ("in", 100, "Precipitation, previous 6 h (liquid)"),
    "qpf_total":  ("in", 100, "Total precipitation since the run started (liquid)"),
    "snow6":      ("in", 10, "Snowfall, previous 6 h (NBM snow amount)"),
    "snow_total": ("in", 10, "Total snowfall since the run started (NBM snow amount)"),
}
CONVERT = {
    "t2m": lambda k: (k - 273.15) * 9 / 5 + 32, "td2m": lambda k: (k - 273.15) * 9 / 5 + 32,
    "wind10": lambda m: m * 2.23694, "gust10": lambda m: m * 2.23694,
    "wdir10": lambda d: d, "tcc": lambda p: p, "vis": lambda m: m / 1609.34,
}


def pack(a, scale):
    out = np.round(np.asarray(a, dtype=np.float64) * scale)
    return [None if not np.isfinite(v) else int(v) for v in out.ravel()]


def step_name(h):
    return f"step_f{h:03d}.json"


def _url(run, h):
    return f"{BASE}/blend.{run:%Y%m%d}/{run:%H}/core/blend.t{run:%H}z.core.f{h:03d}.co.grib2"


def _idx(run, h):
    try:
        return g.http_get(_url(run, h) + ".idx", timeout=30).decode()
    except Exception:
        return None


def _lines(idx):
    rows = [l.split(":") for l in idx.strip().splitlines()]
    offs = [int(r[1]) for r in rows]
    for n, r in enumerate(rows):
        yield ":" + ":".join(r[3:]), offs[n], offs[n + 1] if n + 1 < len(offs) else None


def _find(idx, pattern):
    """Byte range of the deterministic message (lines with prob/percentile/std dev differ)."""
    for line, a, b in _lines(idx):
        if line == pattern:
            return a, b
    return None


def _acc(idx, key, h):
    """(start hour, byte range) of the deterministic accumulation ending at hour h."""
    best = None
    for line, a, b in _lines(idx):
        if not line.startswith(ACC[key]):
            continue
        m = re.fullmatch(re.escape(ACC[key]) + r"(\d+)-(\d+) hour acc fcst:", line)
        if not m or int(m.group(2)) != h:
            continue
        start = int(m.group(1))
        if best is None or start > best[0]:   # shortest window: files chain end to end
            best = (start, (a, b))
    return best


def _get(run, h, rng):
    a, b = rng
    data = g.http_get(_url(run, h), {"Range": f"bytes={a}-" + ("" if b is None else str(b - 1))})
    return g.open_grib_bytes(data)[0]


def _complete(run, max_hour):
    """A run is complete when its last file with temperature (or f048) is posted."""
    idx = _idx(run, 48)
    return idx is not None and ":TMP:2 m above ground:48 hour fcst:" in idx


def find_run(now, runs, lookback):
    t = now.replace(minute=0, second=0, microsecond=0)
    seen = 0
    for back in range(0, 49):
        c = t - dt.timedelta(hours=back)
        if c.hour not in runs:
            continue
        if _complete(c, 48):
            return c
        seen += 1
        if seen > lookback:
            break
    return None


def fetch(ctx):
    o = {**DEFAULTS, **(ctx.options or {})}
    region = {**DEFAULTS["region"], **(o.get("region") or {})}
    runs = [int(r) for r in o["runs"]]
    now = ctx.run_time if ctx.run_time.tzinfo else ctx.run_time.replace(tzinfo=UTC)
    run = find_run(now.astimezone(UTC).replace(tzinfo=None), runs, int(o["lookback_runs"]))
    if run is None:
        raise RuntimeError(f"no complete NBM run among {runs}z in the last {o['lookback_runs']} runs")
    run_iso = run.strftime("%Y-%m-%dT%H:%MZ")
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

    # which forecast files exist, and their idx
    max_hour = int(o["max_hour"])
    with ThreadPoolExecutor(int(o["connections"])) as ex:
        idxs = dict(zip(range(1, max_hour + 1), ex.map(lambda h: _idx(run, h), range(1, max_hour + 1))))
    hours = [h for h, i in idxs.items() if i]
    full = [h for h in hours if INST["t2m"].format(h=h) in idxs[h]]
    fine, coarse = int(o["step_hours"]), int(o["coarse_step_hours"])
    steps_h = [h for h in full if (h <= int(o["fine_until"]) and h % fine == 0) or
               (h > int(o["fine_until"]) and h % coarse == 0)]
    if not steps_h:
        raise RuntimeError("NBM run has no forecast hours with temperature")
    last_full = steps_h[-1]
    # precipitation goes on past the full fields (hourly files to 264 h in every run):
    # add precipitation-only steps every `coarse_step_hours` so 48 h, 72 h ... totals exist
    apcp_hours = [h for h in hours if ACC["apcp"] in idxs[h]]
    last = max(apcp_hours) if apcp_hours else last_full
    steps_h += [h for h in range(last_full + coarse, last + 1, coarse) if h in hours]
    print(f"  {len(hours)} files posted; all fields to {last_full} h, precipitation to {steps_h[-1]} h "
          f"({len(steps_h)} steps)")
    last = steps_h[-1]

    bbox = {"west": region["west"], "east": region["east"], "south": region["south"], "north": region["north"]}
    res = float(o["res"])
    lats, lons = g.target_grid(bbox, res)
    lookup = None

    # download jobs: instantaneous fields at output steps, accumulations from every file to `last`
    jobs = []
    for h in steps_h:
        for k, pat in INST.items():
            r = _find(idxs[h], pat.format(h=h))
            if r:
                jobs.append(("inst", k, h, r))
    acc_hours = [h for h in hours if h <= last]
    for h in acc_hours:
        for k in ACC:
            r = _acc(idxs[h], k, h)
            if r:
                jobs.append(("acc", k, h, r[1]))

    def work(job):
        nonlocal lookup
        kind, k, h, rng = job
        msg, vals = _get(run, h, rng)
        lk = lookup or _lambert_lookup(msg, lats, lons, vals.shape)
        lookup = lk
        return job, _apply(lk, vals)

    with ThreadPoolExecutor(int(o["connections"])) as ex:
        results = list(ex.map(work, jobs))
    print(f"  read {len(results)} fields")

    inst = {(k, h): v for (kind, k, h, _), v in results if kind == "inst"}
    acc = {(k, h): v for (kind, k, h, _), v in results if kind == "acc"}
    zero = np.zeros((len(lats), len(lons)), dtype=np.float64)
    blank = np.full_like(zero, np.nan)

    # running totals by hour, from whatever accumulation windows the files carry
    def totals(key, conv):
        tot, out = zero.copy(), {0: zero.copy()}
        for h in acc_hours:
            v = acc.get((key, h))
            if v is not None:
                tot = tot + np.maximum(np.nan_to_num(conv(v)), 0)
            out[h] = tot.copy()
        return out

    qpf = totals("apcp", lambda mm: mm / 25.4)
    snow = totals("asnow", lambda m: m * 39.3701)

    def before(series, h):
        ks = [k for k in series if k <= h]
        return series[max(ks)] if ks else zero

    snow_last = max([h for (k, h) in acc if k == "asnow"], default=0)
    grid = {"north": float(lats[0]), "south": float(lats[-1]), "west": float(lons[0]), "east": float(lons[-1]),
            "dlat": res, "dlon": res, "ny": len(lats), "nx": len(lons),
            "order": "row-major, north row first, west to east"}
    run_label = run.strftime("%Y-%m-%dT%H:%MZ")
    catalog, total = [], 0
    for h in steps_h:
        vals = {k: CONVERT[k](inst[(k, h)]) if (k, h) in inst else None for k in INST}
        vals["qpf_total"] = before(qpf, h)
        vals["qpf6"] = before(qpf, h) - before(qpf, h - 6)
        ok_snow = h <= snow_last
        vals["snow_total"] = before(snow, h) if ok_snow else None
        vals["snow6"] = before(snow, h) - before(snow, h - 6) if ok_snow else None
        valid = (run + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ")
        # fields this run has at this hour (e.g. no temperature past 48 h)
        has = [k for k in OUT_FIELDS if vals[k] is not None]
        name = step_name(h)
        body = {"run": run_label, "hour": h, "valid": valid, "grid": grid,
                **{k: pack(vals[k], OUT_FIELDS[k][1]) for k in has}}
        path = ctx.save_bytes(name, (json.dumps(body, separators=(",", ":")) + "\n").encode())
        total += path.stat().st_size
        catalog.append({"hour": h, "valid": valid, "file": name, "fields": has})

    out = {
        "model": "NOAA National Blend of Models (NBM) 2.5 km",
        "attribution": "NOAA/NWS National Blend of Models",
        "run": run_iso,
        "updated": dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "grid": grid,
        "fields": {k: {"units": u, "scale": sc, "label": lb} for k, (u, sc, lb) in OUT_FIELDS.items()},
        "steps": catalog,
    }
    path = ctx.save_bytes("latest.json", (json.dumps(out, separators=(",", ":")) + "\n").encode())
    print(f"  wrote {path.name} + {len(catalog)} step files: {grid['ny']}x{grid['nx']} grid, "
          f"{total / 1e6:.1f} MB")
