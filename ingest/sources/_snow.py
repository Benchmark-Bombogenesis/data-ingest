"""Shared output layout for the snowfall percentile / probability sources (nbm-snow, wpc-snow).

Each source writes, in data/<source>/:

  latest.json            catalog: run, grid, legends, and every window with its file name
  snow_<DD>h_f<EEE>.json one accumulation window (DD hours ending at forecast hour EEE):
                         every snowfall percentile and every exceedance probability

Grids are the same compact layout as the other model sources: flat lists of integers,
row-major from the north edge, west to east; real value = int / scale; null = no data.

Colours come from the color-tables repo (config/color-tables.json): percentiles (snowfall
amounts, inches) use `wpc_snow_in`, probabilities (percent) use `nbm_snow_probability_pct`.
"""

import datetime as dt
import json

import numpy as np

from .. import colortables

UTC = dt.timezone.utc
M_TO_IN = 39.37007874015748
PCT_SCALE = 100      # percentiles: hundredths of an inch (the colour table steps at 0.25")
PROB_SCALE = 1       # probabilities: whole percent
AMOUNT_TABLE = "wpc_snow_in"
PROB_TABLE = "nbm_snow_probability_pct"


def legends():
    return {"percentiles": colortables.legend(AMOUNT_TABLE),
            "probabilities": colortables.legend(PROB_TABLE)}


def pack(a, scale):
    out = np.round(np.asarray(a, dtype=np.float64) * scale)
    return [None if not np.isfinite(v) else int(v) for v in out.ravel()]


def threshold_key(inches):
    """0.1 -> "0.1", 1.0 -> "1", 47.99 -> "48" (thresholds are whole tenths of an inch)."""
    return f"{round(inches, 1):g}"


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%MZ")


def grid_meta(lats, lons, res):
    return {"north": round(float(lats[0]), 4), "south": round(float(lats[-1]), 4),
            "west": round(float(lons[0]), 4), "east": round(float(lons[-1]), 4),
            "dlat": res, "dlon": res, "ny": len(lats), "nx": len(lons),
            "order": "row-major, north row first, west to east"}


def window_name(hours, end_hour):
    return f"snow_{hours:02d}h_f{end_hour:03d}.json"


def write_window(ctx, head, run, start_hour, end_hour, pct, prob, exceed="more than"):
    """Save one window file. pct: {percentile: inches grid}, prob: {threshold inches: % grid}.

    `exceed` words the probability: NBM gives P(snow > t), WPC gives P(snow >= t).

    Returns the catalog entry for latest.json.
    """
    hours = end_hour - start_hour
    pct = dict(sorted(pct.items()))
    prob = dict(sorted(prob.items()))
    meta = {
        "run": iso(run),
        "hours": hours,
        "start_hour": start_hour,
        "end_hour": end_hour,
        "start": iso(run + dt.timedelta(hours=start_hour)),
        "end": iso(run + dt.timedelta(hours=end_hour)),
        "percentiles": list(pct),
        "thresholds_in": list(prob),
    }
    body = {
        **head,
        **meta,
        "percentiles": {
            "units": "in", "scale": PCT_SCALE, "levels": list(pct),
            "label": f"{hours}-hour snowfall, percentile (in)",
            "values": {str(p): pack(v, PCT_SCALE) for p, v in pct.items()},
        },
        "probabilities": {
            "units": "%", "scale": PROB_SCALE, "thresholds_in": list(prob),
            "label": f"Probability of {exceed} the threshold of snow in {hours} hours (%)",
            "comparison": ">=" if exceed == "at least" else ">",
            "values": {threshold_key(t): pack(v, PROB_SCALE) for t, v in prob.items()},
        },
    }
    name = window_name(hours, end_hour)
    ctx.save_bytes(name, (json.dumps(body, separators=(",", ":")) + "\n").encode())
    return {"file": name, **meta,
            "max_p50": _max(pct.get(50)),
            "max_p90": _max(pct.get(90))}


def _max(a):
    if a is None or not np.isfinite(a).any():
        return None
    return round(float(np.nanmax(a)), 1)


def write_catalog(ctx, head, windows):
    windows = sorted(windows, key=lambda w: (w["hours"], w["end_hour"]))
    by_hours = {}
    for w in windows:
        by_hours.setdefault(str(w["hours"]), []).append(w["file"])
    out = {**head, "windows": windows, "durations": by_hours}
    path = ctx.save_bytes("latest.json", (json.dumps(out, separators=(",", ":")) + "\n").encode())
    return path


def header(model, attribution, run, grid, **extra):
    return {
        "model": model,
        "attribution": attribution,
        "run": iso(run),
        "updated": dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "grid": grid,
        "legends": legends(),
        **extra,
    }
