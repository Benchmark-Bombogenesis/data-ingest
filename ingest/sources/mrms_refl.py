"""MRMS radar: Seamless Hybrid Scan Reflectivity (SHSR) with surface precipitation type.

Source: NOAA/NCEP MRMS, https://mrms.ncep.noaa.gov/2D/ (0.01° CONUS grid, every
2 minutes): SeamlessHSR (dBZ) and PrecipFlag (surface precipitation type). Grabs the
latest of each, samples both onto the same grid and writes to data/<source>/:

  grid_shsr.json   reflectivity, dBZ (scale 2: half-dBZ steps), only where PrecipFlag
                   says precipitation reaches the ground; null elsewhere
  grid_ptype.json  precipitation type there: 0 rain, 2 snow (the same codes as the
                   models' ptype grids: 0 rain, 1 mix, 2 snow); null elsewhere
  latest.json      valid times, bounds, type codes

PrecipFlag codes: -3 no coverage, 0 no precipitation, 1 warm stratiform rain, 3 snow,
6 convective rain, 7 rain mixed with hail, 10 cold stratiform rain, 91 tropical/
stratiform rain mix, 96 tropical/convective rain mix. It has no freezing rain or sleet,
so there is no mix here: every type but snow counts as rain.

Options (config/sources.yaml):
  bbox      {west, south, east, north}
  res       output resolution in degrees (native 0.01). Both fields are sampled
            (nearest point) straight onto this grid, so the type stays a real category.
  min_dbz   reflectivity below this is left out (default 5)
"""

import numpy as np

from . import _gridutil as g

BASE = "https://mrms.ncep.noaa.gov/2D"
SNOW = 3


def _latest(product):
    msg, vals = g.open_grib_bytes(g.http_get(f"{BASE}/{product}/MRMS_{product}.latest.grib2.gz"))[0]
    return msg, vals


def _regrid(msg, vals, lats, lons):
    """Nearest-neighbour sample of the 0.01° MRMS grid onto the target grid."""
    lat0 = msg.latitudeOfFirstGridPointInDegrees          # north edge, rows go south
    lon0 = msg.longitudeOfFirstGridPointInDegrees - 360.0
    d = msg.iDirectionIncrementInDegrees
    rows = np.clip(np.rint((lat0 - lats) / d).astype(int), 0, vals.shape[0] - 1)
    cols = np.clip(np.rint((lons - lon0) / d).astype(int), 0, vals.shape[1] - 1)
    return vals[np.ix_(rows, cols)]


def fetch(ctx):
    o = ctx.options
    bbox = o.get("bbox", g.DEFAULT_BBOX)
    res = float(o.get("res", 0.03))
    min_dbz = float(o.get("min_dbz", 5))
    lats, lons = g.target_grid(bbox, res)

    rmsg, rvals = _latest("SeamlessHSR")
    fmsg, fvals = _latest("PrecipFlag")
    dbz = _regrid(rmsg, rvals, lats, lons)
    flag = _regrid(fmsg, fvals, lats, lons)

    # only where precipitation reaches the ground, and the radar sees it
    wet = np.isfinite(flag) & (flag > 0) & np.isfinite(dbz) & (dbz >= min_dbz)
    shsr = np.where(wet, dbz, np.nan)
    ptype = np.where(wet, np.where(np.rint(flag) == SNOW, 2.0, 0.0), np.nan)

    ctx.save_bytes("grid_shsr.json", g.grid_json(shsr, lats, lons, 2, 1, "dBZ"))
    ctx.save_bytes("grid_ptype.json", g.grid_json(ptype, lats, lons, 1, 1, "code"))
    ctx.save_json("latest.json", {
        "source": "NOAA MRMS (mrms.ncep.noaa.gov)",
        "product": "SeamlessHSR + PrecipFlag",
        "bounds": bbox,
        "resolution_deg": res,
        "fetched": g.iso(ctx.run_time.replace(tzinfo=None)),
        "valid": g.iso(rmsg.validDate),
        "ptype_valid": g.iso(fmsg.validDate),
        "fields": {
            "shsr": {"grid": "grid_shsr.json", "units": "dBZ"},
            "ptype": {"grid": "grid_ptype.json", "codes": {"0": "rain", "2": "snow"}},
        },
        "max_dbz": round(float(np.nanmax(shsr)), 1) if wet.any() else None,
    })
