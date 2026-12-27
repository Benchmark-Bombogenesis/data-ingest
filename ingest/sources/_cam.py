"""Shared code for the 3 km convection-allowing models (HRRR, RRFS), data only.

Both models post one GRIB2 surface file per forecast hour on AWS Open Data, on the same
NCEP Lambert grid (1799 x 1059, 3 km). For the newest complete run in `runs` this:

  1. reads every forecast hour's .idx and downloads only the records it needs (byte ranges),
  2. resamples them from the Lambert grid to a plain lat/lon grid over `region`,
  3. writes one step_f<HHH>.json per output step and a latest.json catalog, the same split
     layout as the nbm source (a page loads only the step it shows), plus gust_max.png /
     grid_gust_max.json: the max gust over the whole run.

Max gust: the models only carry an instantaneous surface GUST each hour, so `gust_max` at a
step is the highest hourly GUST from hour 1 up to that step (every hourly file is read for
this, not just the output steps). The last step's gust_max is the max over the whole run.

Wind colors: wind10, gust10 and gust_max carry a `legend` taken from the noaa-rrfs color table
(config/colortable_gust_mph.csv: from_mph, to_mph, red, green, blue, alpha). gust_max.png
uses the same table.

Precip type (models with `ptype = True`: HRRR and RRFS): `ptype` at a step is the main type of the
6 h precipitation in `qpf6` (0 rain, 1 mix, 2 snow), the same codes as ecmwf-aifs. Every
hour's precipitation (the difference of the 0-h APCP totals) is split by that hour's
categorical flags (CRAIN, CSNOW, CFRZR, CICEP), and the shares are summed over the window:
snow at 70 % or more is snow, rain at 70 % or more is rain, and anything else, or 20 % or
more freezing rain / sleet, is mix. Where no flag was set in any hour of the window (very
light amounts) the 2 m temperature at the step decides: 34 F or warmer rain, 30 F or colder
snow, between them mix. The map draws qpf6 in the colours of that type.

Options (all sources using this module):
  runs          run hours (UTC) to use (the 00/06/12/18z runs go furthest out)
  region        {south, north, west, east}
  res           output grid spacing in degrees for the step files
  step_hours    spacing of output steps up to `fine_until` h, then `coarse_step_hours`
  max_hour      last forecast hour of the runs in `runs`
  png_res       grid spacing in degrees of gust_max.png (native is ~0.03)
  grid_step     gust_max.png cells averaged per grid_gust_max.json cell
  colortable    color table CSV, relative to the repo root
  points        [{name, lat, lon}]: run max gust at these places, in latest.json
  lookback_runs how many listed runs to walk back looking for a complete one
"""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import _gridutil as g
from .rtma import _lambert_lookup, _apply

UTC = dt.timezone.utc
ROOT = Path(__file__).resolve().parents[2]
MS_TO_MPH = 2.23694

DEFAULTS = {
    "runs": [0, 6, 12, 18],
    "region": {"south": 39.5, "north": 48.5, "west": -78.0, "east": -65.0},
    "res": 0.05,
    "step_hours": 1,
    "fine_until": 18,
    "coarse_step_hours": 3,
    "png_res": 0.025,
    "grid_step": 2,
    "colortable": "config/colortable_gust_mph.csv",
    "points": [],
    "lookback_runs": 3,
    "connections": 8,
}

# instantaneous records read at each output step: key -> idx line (after the date)
INST = {
    "t2m":  ":TMP:2 m above ground:{h} hour fcst:",
    "td2m": ":DPT:2 m above ground:{h} hour fcst:",
    "u10":  ":UGRD:10 m above ground:{h} hour fcst:",
    "v10":  ":VGRD:10 m above ground:{h} hour fcst:",
    "gust10": ":GUST:surface:{h} hour fcst:",
    "tcc":  ":TCDC:entire atmosphere:{h} hour fcst:",   # HRRR; RRFS name set per model
    "vis":  ":VIS:surface:{h} hour fcst:",
    "mslp": ":MSLMA:mean sea level:{h} hour fcst:",      # HRRR; RRFS uses MSLET
    "apcp": ":APCP:surface:0-{h} hour acc fcst:",
    "asnow": ":ASNOW:surface:0-{h} hour acc fcst:",
}

# categorical precip-type flags (1 where that type is falling), read every hour with the
# 0-h APCP total when the model has `ptype`
PTYPE_INST = {
    "crain": ":CRAIN:surface:{h} hour fcst:",
    "csnow": ":CSNOW:surface:{h} hour fcst:",
    "cfrzr": ":CFRZR:surface:{h} hour fcst:",
    "cicep": ":CICEP:surface:{h} hour fcst:",
}
RAIN, MIX, SNOW = 0, 1, 2
PTYPE_RULES = {"snow_share": 0.70, "rain_share": 0.70, "ice_share": 0.20,
               "fallback_rain_f": 34.0, "fallback_snow_f": 30.0}
PTYPE_FIELD = ("class", 1, "Precip type of qpf6: 0 rain, 1 mix, 2 snow (only meaningful where qpf6 > 0)")

OUT_FIELDS = {
    "t2m":        ("F", 1, "2 m temperature"),
    "td2m":       ("F", 1, "2 m dew point"),
    "wind10":     ("mph", 1, "10 m wind speed"),
    "wdir10":     ("deg", 1, "10 m wind direction (from)"),
    "gust10":     ("mph", 1, "Surface wind gust"),
    "gust_max":   ("mph", 1, "Max surface wind gust since the run started (hourly gusts, hour 1 on)"),
    "mslp":       ("hPa", 10, "Mean sea level pressure"),
    "vis":        ("mi", 10, "Visibility"),
    "tcc":        ("%", 1, "Total cloud cover"),
    "qpf6":       ("in", 100, "Precipitation, previous 6 h (liquid)"),
    "qpf_total":  ("in", 100, "Total precipitation since the run started (liquid)"),
    "snow6":      ("in", 10, "Snowfall, previous 6 h (model snow depth accumulation)"),
    "snow_total": ("in", 10, "Total snowfall since the run started (model snow depth accumulation)"),
}
WIND_FIELDS = ("wind10", "gust10", "gust_max")


def step_name(h):
    return f"step_f{h:03d}.json"


def pack(a, scale):
    out = np.round(np.asarray(a, dtype=np.float64) * scale)
    return [None if not np.isfinite(v) else int(v) for v in out.ravel()]


class Model:
    """Where a model's files live and how its records are named."""
    name = ""
    attribution = ""
    inst = INST
    ptype = False   # True: read the categorical precip-type flags and write `ptype`

    def url(self, run, h):
        raise NotImplementedError

    def idx(self, run, h):
        try:
            return g.http_get(self.url(run, h) + ".idx", timeout=30).decode()
        except Exception:
            return None


def _lines(idx):
    rows = [l.split(":") for l in idx.strip().splitlines()]
    offs = [int(r[1]) for r in rows]
    for n, r in enumerate(rows):
        yield ":" + ":".join(r[3:]), offs[n], offs[n + 1] if n + 1 < len(offs) else None


def _find(idx, pattern, h):
    """Byte range of the first record whose line starts with pattern (formatted for hour h).

    HRRR writes whole-day windows in days ("0-2 day acc fcst"), so those are tried too.
    """
    pats = [pattern.format(h=h)]
    if h % 24 == 0:
        pats.append(pattern.replace("{h} hour", "{d} day").format(h=h, d=h // 24))
    for line, a, b in _lines(idx):
        if any(line.startswith(p) for p in pats):
            return a, b
    return None


def find_run(model, now, runs, max_hour, lookback):
    """Newest run in `runs` whose last forecast hour is posted."""
    t = now.replace(minute=0, second=0, microsecond=0)
    seen = 0
    for back in range(0, 49):
        c = t - dt.timedelta(hours=back)
        if c.hour not in runs:
            continue
        idx = model.idx(c, max_hour)
        if idx and ":GUST:surface:" in idx:
            return c
        seen += 1
        if seen > lookback:
            break
    return None


def _earth_relative(msg, u, v, lons):
    """Rotate grid-relative Lambert u/v to earth-relative (NCEP convention)."""
    if not msg["uvRelativeToGrid"]:
        return u, v
    p = msg.projparams
    n = np.sin(np.radians(p["lat_1"]))
    lov = p["lon_0"] - 360 if p["lon_0"] > 180 else p["lon_0"]
    ang = np.radians(n * (lons - lov))
    c, s = np.cos(ang), np.sin(ang)
    return c * u + s * v, -s * u + c * v


def precip_type(data, hours, steps_h, total, zero):
    """Rain, snow and ice (freezing rain + sleet) liquid amounts of the 6 h before each step.

    Each hour's precipitation goes to the types flagged at the end of that hour, split evenly
    when several are flagged; an hour with precipitation but no flag counts towards none.
    Returns {step hour: (rain, snow, ice)} in inches.
    """
    cum = {0: (zero, zero, zero)}
    rain, snow, ice = zero, zero, zero
    prev = zero
    for h in hours:
        a = total("apcp", h, lambda mm: mm / 25.4)
        if a is None:   # hour missing APCP: its precipitation lands in the next hour that has it
            cum[h] = (rain, snow, ice)
            continue
        amt = np.maximum(np.nan_to_num(a) - np.nan_to_num(prev), 0)
        prev = a
        flag = lambda k: np.nan_to_num(data.get((k, h), zero)) > 0.5
        r, s = flag("crain"), flag("csnow")
        i = flag("cfrzr") | flag("cicep")
        n = r.astype(float) + s + i
        share = np.divide(amt, n, out=np.zeros_like(amt), where=n > 0)
        rain, snow, ice = rain + share * r, snow + share * s, ice + share * i
        cum[h] = (rain, snow, ice)
    out = {}
    for h in steps_h:
        p = max(h - 6, 0)
        out[h] = tuple(np.maximum(a - b, 0) for a, b in zip(cum[h], cum[p]))
    return out


def ptype_class(rain, snow, ice, t2m_f, pr=PTYPE_RULES):
    """0 rain, 1 mix, 2 snow from the window's rain / snow / ice amounts (see the module doc)."""
    known = rain + snow + ice
    cls = np.full(known.shape, float(MIX))
    has = known > 0
    cls[has & (snow >= pr["snow_share"] * known)] = SNOW
    cls[has & (rain >= pr["rain_share"] * known)] = RAIN
    cls[has & (ice >= pr["ice_share"] * known)] = MIX
    if t2m_f is not None:
        none = ~has & np.isfinite(t2m_f)
        cls[none & (t2m_f >= pr["fallback_rain_f"])] = RAIN
        cls[none & (t2m_f <= pr["fallback_snow_f"])] = SNOW
    return cls


def fetch(ctx, model, defaults):
    o = {**DEFAULTS, **defaults, **(ctx.options or {})}
    region = {**DEFAULTS["region"], **(o.get("region") or {})}
    runs = [int(r) for r in o["runs"]]
    max_hour = int(o["max_hour"])
    now = ctx.run_time if ctx.run_time.tzinfo else ctx.run_time.replace(tzinfo=UTC)
    run = find_run(model, now.astimezone(UTC).replace(tzinfo=None), runs, max_hour, int(o["lookback_runs"]))
    if run is None:
        raise RuntimeError(f"no complete {model.name} run among {runs}z in the last {o['lookback_runs']} runs")
    run_iso = run.strftime("%Y-%m-%dT%H:%MZ")
    hours = list(range(1, max_hour + 1))
    fine, coarse, fine_until = int(o["step_hours"]), int(o["coarse_step_hours"]), int(o["fine_until"])
    steps_h = [h for h in hours if (h <= fine_until and h % fine == 0) or (h > fine_until and h % coarse == 0)]
    want_fields = set(OUT_FIELDS) | ({"ptype"} if model.ptype else set())

    # Skip a run that is already saved, unless the saved file was written with other
    # fields or steps (the code or options changed since): then rebuild it.
    latest = ctx.out_dir / "latest.json"
    if latest.exists():
        try:
            old = json.loads(latest.read_text())
            if (old.get("run") == run_iso and set(old.get("fields", {})) == want_fields
                    and [st.get("hour") for st in old.get("steps", [])] == steps_h
                    and old.get("grid", {}).get("dlat") == float(o["res"])
                    and all("file" in st for st in old.get("steps", []))):
                print(f"  {run_iso} already saved - nothing to do")
                return
        except ValueError:
            pass
    print(f"  {model.name} run {run_iso}")

    with ThreadPoolExecutor(int(o["connections"])) as ex:
        idxs = dict(zip(hours, ex.map(lambda h: model.idx(run, h), hours)))
    missing = [h for h, i in idxs.items() if not i]
    if missing:
        raise RuntimeError(f"{model.name} {run_iso} is missing hours {missing}")

    # jobs: every field at output steps, GUST at every hour (for the running max)
    jobs = []
    for h in hours:
        keys = dict(model.inst) if h in steps_h else {"gust10": model.inst["gust10"]}
        if model.ptype:
            keys.update(apcp=model.inst["apcp"], **PTYPE_INST)
        for k, pat in keys.items():
            r = _find(idxs[h], pat, h)
            if r:
                jobs.append((k, h, r))
            elif k == "gust10":
                raise RuntimeError(f"{model.name} f{h:03d} has no surface GUST")
    print(f"  {len(hours)} hours, {len(steps_h)} output steps, {len(jobs)} records to read")

    res, png_res = float(o["res"]), float(o["png_res"])
    lats, lons = g.target_grid(region, res)
    plats, plons = g.target_grid(region, png_res)
    lookups = {}
    first_msg = {}

    def work(job):
        k, h, (a, b) = job
        rng = f"bytes={a}-" + ("" if b is None else str(b - 1))
        msg, vals = g.open_grib_bytes(g.http_get(model.url(run, h), {"Range": rng}))[0]
        if "out" not in lookups:   # same grid for every record; a race only repeats the work
            lookups["png"] = _lambert_lookup(msg, plats, plons, vals.shape)
            lookups["out"] = _lambert_lookup(msg, lats, lons, vals.shape)
            first_msg["m"] = msg
        out = _apply(lookups["out"], vals)
        fine_gust = _apply(lookups["png"], vals) if k == "gust10" else None
        return k, h, out, fine_gust

    with ThreadPoolExecutor(int(o["connections"])) as ex:
        results = list(ex.map(work, jobs))
    data = {(k, h): v for k, h, v, _ in results}
    fine_gust = {h: f for k, h, _, f in results if f is not None}

    # running max gust (coarse grid for steps, fine grid for the PNG)
    gmax, gmax_fine, gmax_at = None, None, {}
    for h in hours:
        v = data[("gust10", h)]
        gmax = v if gmax is None else np.fmax(gmax, v)
        gmax_fine = fine_gust[h] if gmax_fine is None else np.fmax(gmax_fine, fine_gust[h])
        if h in steps_h:
            gmax_at[h] = gmax * MS_TO_MPH

    LON = np.broadcast_to(lons, (len(lats), len(lons)))
    zero = np.zeros((len(lats), len(lons)))

    def total(key, h, conv):
        if h <= 0:
            return zero
        v = data.get((key, h))
        return None if v is None else np.maximum(conv(v), 0)

    out_fields = dict(OUT_FIELDS)
    ptype_at = {}
    if model.ptype:
        out_fields["ptype"] = PTYPE_FIELD
        ptype_at = precip_type(data, hours, steps_h, total, zero)

    grid = {"north": float(lats[0]), "south": float(lats[-1]), "west": float(lons[0]), "east": float(lons[-1]),
            "dlat": res, "dlon": res, "ny": len(lats), "nx": len(lons),
            "order": "row-major, north row first, west to east"}
    steps, step_bytes = [], 0
    for h in steps_h:
        f = lambda k: data.get((k, h))
        vals = {k: None for k in OUT_FIELDS}
        if f("t2m") is not None:
            vals["t2m"] = (f("t2m") - 273.15) * 9 / 5 + 32
        if f("td2m") is not None:
            vals["td2m"] = (f("td2m") - 273.15) * 9 / 5 + 32
        if f("u10") is not None and f("v10") is not None:
            u, v = _earth_relative(first_msg["m"], f("u10"), f("v10"), LON)
            vals["wind10"] = np.hypot(u, v) * MS_TO_MPH
            vals["wdir10"] = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
        vals["gust10"] = f("gust10") * MS_TO_MPH
        vals["gust_max"] = gmax_at[h]
        if f("mslp") is not None:
            vals["mslp"] = f("mslp") / 100.0
        if f("vis") is not None:
            vals["vis"] = f("vis") / 1609.34
        if f("tcc") is not None:
            vals["tcc"] = f("tcc")
        # 0-h accumulations: totals come straight from the file; 6 h amounts are differences
        prev = max(h - 6, 0)
        q, q0 = total("apcp", h, lambda mm: mm / 25.4), total("apcp", prev, lambda mm: mm / 25.4)
        s, s0 = total("asnow", h, lambda m: m * 39.3701), total("asnow", prev, lambda m: m * 39.3701)
        if q is not None:
            vals["qpf_total"] = q
            if q0 is not None:
                vals["qpf6"] = np.maximum(q - q0, 0)
        if s is not None:
            vals["snow_total"] = s
            if s0 is not None:
                vals["snow6"] = np.maximum(s - s0, 0)
        if model.ptype:
            vals["ptype"] = ptype_class(*ptype_at[h], vals["t2m"])
        valid = (run + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ")
        has = [k for k in out_fields if vals.get(k) is not None]
        name = step_name(h)
        body = {"run": run_iso, "hour": h, "valid": valid, "grid": grid,
                **{k: pack(vals[k], out_fields[k][1]) for k in has}}
        step_bytes += ctx.save_bytes(name, (json.dumps(body, separators=(",", ":")) + "\n").encode()).stat().st_size
        steps.append({"hour": h, "valid": valid, "file": name, "fields": has})

    # run max gust layer: PNG overlay + number grid, colored with the noaa-rrfs table
    table = g.read_colortable(ROOT / o["colortable"])
    legend = g.colortable_legend(table)
    gmax_png = gmax_fine * MS_TO_MPH
    ctx.save_bytes("gust_max.png", g.png_bytes(g.colorize_table(gmax_png, table)))
    ctx.save_bytes("grid_gust_max.json", g.grid_json(gmax_png, plats, plons, 1, int(o["grid_step"]), "mph"))
    fin = np.isfinite(gmax_png)
    layer = {
        "label": f"Max surface wind gust, hours 1-{max_hour}",
        "units": "mph",
        "image": "gust_max.png",
        "grid": "grid_gust_max.json",
        "bounds": {k: region[k] for k in ("west", "south", "east", "north")},
        "resolution_deg": png_res,
        "from": (run + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ"),
        "to": (run + dt.timedelta(hours=max_hour)).strftime("%Y-%m-%dT%H:%MZ"),
        "max": round(float(np.nanmax(gmax_png)), 1) if fin.any() else None,
        "legend": legend,
        "points": g.sample_points(o.get("points"), plats, plons, gmax_png, 1),
    }

    fields = {k: {"units": u, "scale": sc, "label": lb} for k, (u, sc, lb) in out_fields.items()}
    for k in WIND_FIELDS:
        fields[k]["legend"] = legend
    out = {
        "model": model.name,
        "attribution": model.attribution,
        "run": run_iso,
        "updated": dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "grid": grid,
        "fields": fields,
        "gust_max": layer,
        "steps": steps,
    }
    path = ctx.save_bytes("latest.json", (json.dumps(out, separators=(",", ":")) + "\n").encode())
    print(f"  wrote {path.name} + {len(steps)} step files: {grid['ny']}x{grid['nx']} grid, "
          f"{step_bytes / 1e6:.1f} MB; run max gust {layer['max']} mph")
