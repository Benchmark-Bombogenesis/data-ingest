"""MRMS accumulated precipitation (QPE) over several periods.

Source: NOAA/NCEP MRMS, https://mrms.ncep.noaa.gov/2D/ (0.01° CONUS grid,
updated hourly). For each period, grabs the latest file, crops to the bbox,
and writes to data/<source>/:

  qpe_01h.png ... qpe_72h.png   transparent overlays (EPSG:4326, inches)
  grid_01h.json ... grid_72h.json  the same totals as compact number grids (hundredths of an inch)
  latest.json                   valid times, bounds, legend, max, point values

Options (config/sources.yaml):
  periods   hours to fetch: any of 1, 3, 6, 12, 24, 48, 72
  product   "MultiSensor" (radar + gauges, best) or "RadarOnly" (faster)
  pass      1 or 2, MultiSensor only. Pass 2 has more gauges, ~1 hr later.
  bbox      {west, south, east, north}
  res       output resolution in degrees (native 0.01)
  points    [{name, lat, lon}] to report values at
"""

import numpy as np

from . import _gridutil as g

BASE = "https://mrms.ncep.noaa.gov/2D"
MM_PER_IN = 25.4

# Inches; similar to the NWS precip scale.
STOPS = [
    (0.01, "#c8f0c8"), (0.10, "#78c878"), (0.25, "#3c9b3c"), (0.50, "#1e6e1e"),
    (0.75, "#f0f064"), (1.00, "#f0c832"), (1.50, "#f09632"), (2.00, "#f05a32"),
    (3.00, "#c8281e"), (4.00, "#a01e64"), (6.00, "#c864c8"), (8.00, "#f0b4f0"),
    (10.0, "#ffffff"),
]


def product_name(product, hours, pass_):
    hh = f"{int(hours):02d}H"
    if product == "RadarOnly":
        return f"RadarOnly_QPE_{hh}"
    return f"MultiSensor_QPE_{hh}_Pass{int(pass_)}"


def fetch(ctx):
    o = ctx.options
    periods = o.get("periods", [1, 3, 6, 12, 24, 48, 72])
    product = o.get("product", "MultiSensor")
    pass_ = o.get("pass", 2)
    bbox = o.get("bbox", g.DEFAULT_BBOX)
    res = float(o.get("res", 0.02))
    lats, lons = g.target_grid(bbox, res)

    out = {
        "source": "NOAA MRMS (mrms.ncep.noaa.gov)",
        "product": product if product == "RadarOnly" else f"{product} Pass {pass_}",
        "units": "in",
        "bounds": bbox,  # image covers exactly this box, north-up
        "resolution_deg": res,
        "legend": g.legend(STOPS, "in"),
        "fetched": g.iso(ctx.run_time.replace(tzinfo=None)),
        "periods": {},
    }

    failures = []
    for hrs in periods:
        name = product_name(product, hrs, pass_)
        key = f"{int(hrs):02d}h"
        try:
            data = g.http_get(f"{BASE}/{name}/MRMS_{name}.latest.grib2.gz")
            msg, vals = g.open_grib_bytes(data)[0]
            inches = _regrid(msg, vals, lats, lons) / MM_PER_IN
            fname = f"qpe_{key}.png"
            ctx.save_bytes(fname, g.png_bytes(g.colorize(inches, STOPS)))
            # number grid (hundredths of an inch) for map readers that colour the data themselves
            ctx.save_bytes(f"grid_{key}.json", g.grid_json(inches, lats, lons, 100, int(o.get("grid_step", 2)), "in"))
            valid = msg.validDate
            out["periods"][key] = {
                "hours": int(hrs),
                "product": name,
                "valid": g.iso(valid),
                "image": fname,
                "grid": f"grid_{key}.json",
                "max_in": round(float(np.nanmax(inches)), 2) if np.isfinite(inches).any() else None,
                "points": g.sample_points(o.get("points"), lats, lons, inches),
            }
        except Exception as e:  # keep the other periods if one fails
            failures.append(f"{key}: {e}")
            print(f"  {key} failed: {e}")

    if not out["periods"]:
        raise RuntimeError("all MRMS periods failed: " + "; ".join(failures))
    ctx.save_json("latest.json", out)
    if failures:
        raise RuntimeError("some MRMS periods failed: " + "; ".join(failures))


def _regrid(msg, vals, lats, lons):
    """Nearest-neighbour sample of the 0.01° MRMS grid onto the target grid."""
    lat0 = msg.latitudeOfFirstGridPointInDegrees          # north edge, rows go south
    lon0 = msg.longitudeOfFirstGridPointInDegrees - 360.0
    d = msg.iDirectionIncrementInDegrees
    rows = np.clip(np.rint((lat0 - lats) / d).astype(int), 0, vals.shape[0] - 1)
    cols = np.clip(np.rint((lons - lon0) / d).astype(int), 0, vals.shape[1] - 1)
    sub = vals[np.ix_(rows, cols)]
    return np.where(sub < 0, np.nan, sub)  # MRMS uses -1/-3 for no coverage
