"""ECMWF AIFS Single (0.25 deg) for the bombogenesis model maps.

Ported from the ecmwf-aifs repo (aifs_kmz.py): same run detection, mirrors,
HTTP byte-range downloads and precip-type logic, but instead of KMZ files it
writes one small JSON grid file for the website to draw.

For the newest complete run it:
  1. reads each forecast hour's .index and downloads only the fields listed in
     FIELDS (byte ranges), several hours in parallel,
  2. decodes them with eccodes and crops to the region in config/sources.yaml,
  3. writes data/<source>/latest.json (see "Output" below).

If a local latest.json already holds the newest run, it does nothing. With R2 on,
outputs aren't kept locally, so the schedule runs it just after each run is out.

Output (latest.json):
  run, updated, model, attribution
  grid:   south/north/west/east (degrees, grid-point centres), dlat/dlon, ny, nx.
          Values are flat lists, row-major, north row first, west to east.
  fields: {name: {units, scale, label}}. Stored integers; real value = int / scale.
          null = missing.
  steps:  [{hour, valid, <field>: [ints...]}, ...]

Data: ECMWF Open Data, CC-BY-4.0. Graphics must credit ECMWF.
"""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

UTC = dt.timezone.utc
MIRRORS = {
    "ecmwf": "https://data.ecmwf.int/forecasts",
    "aws": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
}
USER_AGENT = "Benchmark-Bombogenesis data-ingest (github.com/Benchmark-Bombogenesis/data-ingest)"

# Fields pulled from each forecast hour: (levtype, param, level or None)
PL_T_LEVELS = [1000, 925, 850, 700]
FIELDS = (
    [("sfc", p, None) for p in ("tp", "sf", "msl", "2t", "2d", "sp", "10u", "10v", "tcc")]
    + [("pl", "t", lv) for lv in PL_T_LEVELS]
    + [("pl", "gh", 500)]
)

# Output fields: name -> (units, scale, label). Stored as round(value * scale).
OUT_FIELDS = {
    "t2m":       ("F", 1, "2 m temperature"),
    "td2m":      ("F", 1, "2 m dew point"),
    "wind10":    ("mph", 1, "10 m wind speed"),
    "wdir10":    ("deg", 1, "10 m wind direction (from)"),
    "mslp":      ("hPa", 10, "Mean sea level pressure"),
    "qpf6":      ("in", 100, "Precipitation, previous 6 h (liquid)"),
    "qpf_total": ("in", 100, "Total precipitation since T+0 (liquid)"),
    "snow6":     ("in", 10, "Snowfall, previous 6 h (10:1 ratio)"),
    "snow_total": ("in", 10, "Total snowfall since T+0 (10:1 ratio)"),
    "ptype":     ("class", 1, "Precip type: 0 rain, 1 mix, 2 snow (only meaningful where qpf6 > 0)"),
    "t850":      ("C", 1, "850 hPa temperature"),
    "h500":      ("dam", 1, "500 hPa height"),
    "tcc":       ("%", 1, "Total cloud cover"),
}

RAIN, MIX, SNOW = 0, 1, 2
PTYPE = {  # same defaults as aifs_kmz.py [ptype]
    "snow_frac_snow": 0.70, "snow_frac_rain": 0.30, "freezing_t2": 0.0,
    "warm_nose_min": 1.0, "cold_column_max": -1.0, "cold_tw2_max": -0.5,
    "snow_max_tw2": 1.5, "rain_min_tw2": 4.0,
}

DEFAULTS = {
    "region": {"south": 39.5, "north": 48.5, "west": -78.0, "east": -65.0},
    "first_hour": 6, "max_hour": 144, "step_hours": 6,
    "lookback_runs": 4, "mirrors": ["ecmwf", "aws"], "connections": 8,
}


# --------------------------------------------------------------------------- download
class Downloader:
    def __init__(self, base, timeout=60, retries=4):
        self.base, self.timeout, self.retries = base.rstrip("/"), timeout, retries
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self.bytes = 0

    def url(self, run, step, ext):
        d, h = run.strftime("%Y%m%d"), run.strftime("%H")
        return f"{self.base}/{d}/{h}z/aifs-single/0p25/oper/{d}{h}0000-{step}h-oper-fc.{ext}"

    def get(self, url, rng=None, retries=None):
        headers = {"Range": "bytes=%d-%d" % rng} if rng else {}
        tries = retries or self.retries
        for attempt in range(1, tries + 1):
            try:
                r = self.s.get(url, headers=headers, timeout=self.timeout)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                if rng and (r.status_code != 206 or len(r.content) != rng[1] - rng[0] + 1):
                    raise IOError("bad range response (HTTP %s, %d bytes)" % (r.status_code, len(r.content)))
                self.bytes += len(r.content)
                return r.content
            except Exception:  # noqa: BLE001
                if attempt == tries:
                    raise
                time.sleep(min(60, 2 ** attempt))
        return None

    def index(self, run, step, retries=None):
        raw = self.get(self.url(run, step, "index"), retries=retries)
        if raw is None:
            return None
        return [json.loads(l) for l in raw.decode().splitlines() if l.strip()]


def select_fields(idx):
    out = []
    for levtype, param, lev in FIELDS:
        hit = [e for e in idx if e.get("param") == param and e.get("levtype") == levtype
               and (lev is None or str(e.get("levelist")) == str(lev))]
        if not hit:
            raise KeyError("field %s/%s/%s missing from index" % (levtype, param, lev))
        out.append(hit[0])
    return out


def download_step(dl, run, step, dest: Path):
    idx = dl.index(run, step)
    if idx is None:
        raise FileNotFoundError("index missing for F%03d" % step)
    url = dl.url(run, step, "grib2")
    parts = [dl.get(url, (int(e["_offset"]), int(e["_offset"]) + int(e["_length"]) - 1))
             for e in sorted(select_fields(idx), key=lambda e: e["_offset"])]
    dest.write_bytes(b"".join(parts))


def find_run(dls, last_step, lookback, now):
    """Newest run whose last forecast hour is published, checking each mirror."""
    base = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 6 * 6)
    for i in range(lookback + 1):
        run = base - dt.timedelta(hours=6 * i)
        for name, dl in dls.items():
            try:
                if dl.index(run, last_step, retries=2) is not None:
                    return run, name
            except Exception as e:  # noqa: BLE001 - busy mirror, try the next one
                print(f"  {name} busy for {run:%Y%m%d %HZ} ({e})")
    return None, None


# --------------------------------------------------------------------------- decode
def read_grib(path: Path, region):
    """{key: 2D float32 array cropped to region, north row first}, plus lats/lons."""
    import eccodes as ec
    fields, lats_c, lons_c = {}, None, None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = ec.codes_get(gid, "shortName")
                tol = ec.codes_get(gid, "typeOfLevel")
                key = "%s%d" % (sn, ec.codes_get(gid, "level")) if tol == "isobaricInhPa" else sn
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                vals = ec.codes_get_values(gid).reshape(nj, ni)
                lat1 = ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                lon1 = ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                di = ec.codes_get(gid, "iDirectionIncrementInDegrees")
                dj = ec.codes_get(gid, "jDirectionIncrementInDegrees")
                jpos = ec.codes_get(gid, "jScansPositively")
                lats = lat1 + (dj if jpos else -dj) * np.arange(nj)
                lons = ((lon1 + di * np.arange(ni) + 180.0) % 360.0) - 180.0
                order = np.argsort(lons)
                vals, lons = vals[:, order], lons[order]
                if lats[0] < lats[-1]:
                    vals, lats = vals[::-1], lats[::-1]
                jj = np.where((lats <= region["north"] + 1e-6) & (lats >= region["south"] - 1e-6))[0]
                ii = np.where((lons >= region["west"] - 1e-6) & (lons <= region["east"] + 1e-6))[0]
                fields[key] = vals[jj[0]:jj[-1] + 1, ii[0]:ii[-1] + 1].astype(np.float32)
                fields[key + ":stepRange"] = ec.codes_get(gid, "stepRange")
                fields[key + ":units"] = ec.codes_get(gid, "units")
                lats_c, lons_c = lats[jj[0]:jj[-1] + 1], lons[ii[0]:ii[-1] + 1]
            finally:
                ec.codes_release(gid)
    return fields, lats_c, lons_c


# --------------------------------------------------------------------------- meteorology
def wet_bulb_c(t_c, td_c):
    """Stull (2011) wet-bulb from T and RH (Magnus). Valid ~ -20..50 C."""
    es = lambda t: 6.112 * np.exp(17.62 * t / (243.12 + t))  # noqa: E731
    rh = np.clip(100.0 * es(td_c) / es(t_c), 5.0, 100.0)
    return (t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t_c + rh)
            - np.arctan(rh - 1.676331) + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
            - 4.686035)


def classify_ptype(snow_frac, t2, tw2, t_warm, pc=PTYPE):
    """Same decision as aifs_kmz.py: AIFS snow fraction, then cold-column, warm-surface,
    freezing-rain and warm-nose checks. Sleet and freezing rain are reported as MIX."""
    cls = np.full(snow_frac.shape, MIX, np.uint8)
    cls[snow_frac >= pc["snow_frac_snow"]] = SNOW
    cls[snow_frac <= pc["snow_frac_rain"]] = RAIN
    cold = (t_warm <= pc["cold_column_max"]) & (tw2 <= pc["cold_tw2_max"])
    cls[cold] = SNOW
    cls[(cls == SNOW) & (tw2 > pc["snow_max_tw2"])] = MIX
    cls[(cls != RAIN) & (tw2 > pc["rain_min_tw2"])] = RAIN
    frz = (t2 <= pc["freezing_t2"]) & ~cold
    warm_nose = t_warm > pc["warm_nose_min"]
    cls[frz & (cls == RAIN)] = MIX
    cls[frz & (cls == SNOW) & warm_nose] = MIX
    return cls


def accum_mm(f, key):
    a = f[key].astype(np.float32)
    return a * 1000.0 if f.get(key + ":units") == "m" else a


def since_start(step_range):
    try:
        a, _ = (int(x) for x in str(step_range).split("-"))
        return a == 0
    except ValueError:
        return True


def c_to_f(c):
    return c * 9.0 / 5.0 + 32.0


def pack(a, scale):
    out = np.round(np.asarray(a, dtype=np.float64) * scale)
    return [None if not np.isfinite(v) else int(v) for v in out.ravel()]


# --------------------------------------------------------------------------- main
def fetch(ctx):
    o = {**DEFAULTS, **(ctx.options or {})}
    region = {**DEFAULTS["region"], **(o.get("region") or {})}
    step_h = int(o["step_hours"])
    hours = list(range(int(o["first_hour"]), int(o["max_hour"]) + 1, step_h))
    now = ctx.run_time if ctx.run_time.tzinfo else ctx.run_time.replace(tzinfo=UTC)

    dls = {m: Downloader(MIRRORS[m]) for m in o["mirrors"]}
    run, mirror = find_run(dls, hours[-1], int(o["lookback_runs"]), now)
    if run is None:
        raise RuntimeError("no complete AIFS run found in the last %s runs" % o["lookback_runs"])
    run_iso = run.strftime("%Y-%m-%dT%H:%MZ")

    latest = ctx.out_dir / "latest.json"
    if latest.exists():
        try:
            if json.loads(latest.read_text()).get("run") == run_iso:
                print(f"  {run_iso} already saved - nothing to do")
                return
        except ValueError:
            pass
    print(f"  newest run {run_iso} on {mirror}")

    dl = dls[mirror]
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = {s: tmp / f"f{s:03d}.grib2" for s in hours}
        with ThreadPoolExecutor(int(o["connections"])) as ex:
            for fut in [ex.submit(download_step, Downloader(MIRRORS[mirror]), run, s, p)
                        for s, p in paths.items()]:
                fut.result()
        size = sum(p.stat().st_size for p in paths.values())
        print(f"  downloaded {len(hours)} hours, {size / 1e6:.0f} MB in {time.time() - t0:.0f} s")

        steps, grid = [], None
        prev_tp = prev_sf = None
        tot_tp = tot_sf = None
        for s in hours:
            f, lats, lons = read_grib(paths[s], region)
            tp, sf = np.maximum(accum_mm(f, "tp"), 0), np.maximum(accum_mm(f, "sf"), 0)
            if since_start(f.get("tp:stepRange", "")):
                # accumulated since T+0: 6 h amount = difference from the previous hour
                d_tp = tp - (prev_tp if prev_tp is not None else 0)
                d_sf = sf - (prev_sf if prev_sf is not None else 0)
                tot_tp, tot_sf, prev_tp, prev_sf = tp, sf, tp, sf
            else:
                # 6 h windows: running total
                d_tp, d_sf = tp, sf
                tot_tp = tp if tot_tp is None else tot_tp + tp
                tot_sf = sf if tot_sf is None else tot_sf + sf
            d_tp, d_sf = np.maximum(d_tp, 0), np.maximum(d_sf, 0)

            t2 = f["2t"] - 273.15
            td2 = np.minimum(f["2d"] - 273.15, t2)
            tw2 = wet_bulb_c(t2, td2)
            sp_hpa = f["sp"] / 100.0
            aloft = np.stack([np.where(lv < sp_hpa - 5, f["t%d" % lv] - 273.15, -np.inf)
                              for lv in PL_T_LEVELS])
            t_warm = aloft.max(axis=0)
            t_warm = np.where(np.isfinite(t_warm), t_warm, t2)
            snow_frac = np.where(d_tp > 1e-3, np.clip(d_sf / np.maximum(d_tp, 1e-6), 0, 1), 0)
            ptype = classify_ptype(snow_frac, t2, tw2, t_warm)

            u, v = f["10u"], f["10v"]
            tcc = f["tcc"] * (100.0 if np.nanmax(f["tcc"]) <= 1.0 else 1.0)
            mm_to_in = 1 / 25.4
            vals = {
                "t2m": c_to_f(t2), "td2m": c_to_f(td2),
                "wind10": np.hypot(u, v) * 2.23694,
                "wdir10": (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0,
                "mslp": f["msl"] / 100.0,
                "qpf6": d_tp * mm_to_in, "qpf_total": tot_tp * mm_to_in,
                # sf is snowfall as water equivalent; x10 for a 10:1 snow depth
                "snow6": d_sf * mm_to_in * 10, "snow_total": tot_sf * mm_to_in * 10,
                "ptype": ptype, "t850": f["t850"] - 273.15,
                "h500": f["gh500"] / 10.0, "tcc": tcc,
            }
            steps.append({
                "hour": s,
                "valid": (run + dt.timedelta(hours=s)).strftime("%Y-%m-%dT%H:%MZ"),
                **{k: pack(vals[k], OUT_FIELDS[k][1]) for k in OUT_FIELDS},
            })
            if grid is None:
                grid = {"north": float(lats[0]), "south": float(lats[-1]),
                        "west": float(lons[0]), "east": float(lons[-1]),
                        "dlat": 0.25, "dlon": 0.25, "ny": len(lats), "nx": len(lons),
                        "order": "row-major, north row first, west to east"}

    out = {
        "model": "ECMWF AIFS Single 0.25°",
        "attribution": "ECMWF Open Data (CC BY 4.0)",
        "run": run_iso,
        "updated": dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "grid": grid,
        "fields": {k: {"units": u, "scale": sc, "label": lb} for k, (u, sc, lb) in OUT_FIELDS.items()},
        "steps": steps,
    }
    # compact JSON, written through the runner so it is stamped for retention and,
    # when R2 is set up, uploaded there
    path = ctx.save_bytes("latest.json", (json.dumps(out, separators=(",", ":")) + "\n").encode())
    print(f"  wrote {path.name}: {grid['ny']}x{grid['nx']} grid, {len(steps)} hours, "
          f"{path.stat().st_size / 1e3:.0f} KB")
