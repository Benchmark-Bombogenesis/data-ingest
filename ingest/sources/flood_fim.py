"""River flood inundation (NOAA FIM) for the bombogenesis map reader. Data only.

Based on the flood-inundation-mapping repo (fimkmz), which builds KMZs for TruVu.
For each river forecast point (NWS LID) it saves the flood extents as compact
polygons instead:

  action / minor / moderate / major   OWP stage-based CatFIM extents at the NWS flood stages
  observed                            CatFIM extent at or just below the current observed stage
  crest                               CatFIM extent at or just below the RFC forecast crest
  rfc_5day_max, nwm_analysis          OWP flow-based (HAND) forecast extents near the gauge (experimental)

Outputs in data/<source>/:
  latest.json   every site: name, location, area, flood stages, observed stage and
                RFC crest (with category), and which layers it has
  <LID>.json    that site's polygons

Polygons: {"layers": {name: [polygon, ...]}}, each polygon a list of rings, each ring a
flat [lon, lat, lon, lat, ...] list of integers (degrees x 100000, about 1 m) where every
point after the first is the difference from the one before.

Sources: NOAA/NWS Office of Water Prediction (maps.water.noaa.gov) and the National Water
Prediction Service API (api.water.noaa.gov). Public domain. OWP marks the forecast
inundation services experimental.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ARCGIS = "https://maps.water.noaa.gov/server/rest/services"
NWPS = "https://api.water.noaa.gov/nwps/v1"
CATFIM = "fim_libs/static_stage_based_catfim"
# category -> (threshold layer, 1-ft interval layer)
CATFIM_LAYERS = {"action": (3, 2), "minor": (6, 5), "moderate": (9, 8), "major": (12, 11)}
FORECASTS = {
    "rfc_5day_max": "rfc/rfc_based_5day_max_inundation_extent",
    "nwm_analysis": "nwm/ana_inundation_extent",
}
CATS = ["action", "minor", "moderate", "major"]
SCALE = 100_000

S = requests.Session()
S.headers["User-Agent"] = "Benchmark-Bombogenesis data-ingest (flood inundation)"


def _req(method, url, params=None, retries=4, timeout=120):
    for attempt in range(retries):
        try:
            r = S.post(url, data=params, timeout=timeout) if method == "POST" else S.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            d = r.json()
            if isinstance(d, dict) and "error" in d:
                raise RuntimeError(f"{url}: {d['error']}")
            return d
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def _query(service, layer, where="1=1", bbox=None, fields="*", geometry=True, offset_deg=None):
    """Features from an OWP FeatureServer layer, fetched in chunks by object id."""
    url = f"{ARCGIS}/{service}/FeatureServer/{layer}/query"
    base = {"where": where}
    if bbox:
        base.update({"geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope",
                     "inSR": "4326", "spatialRel": "esriSpatialRelIntersects"})
    if not geometry:
        d = _req("POST", url, {**base, "outFields": fields, "returnGeometry": "false", "f": "json"})
        return [{"properties": f["attributes"]} for f in d.get("features", [])]
    ids = sorted(_req("POST", url, {**base, "returnIdsOnly": "true", "f": "json"}).get("objectIds") or [])
    out = []
    for i in range(0, len(ids), 200):
        p = {"objectIds": ",".join(map(str, ids[i:i + 200])), "outFields": fields, "outSR": "4326",
             "geometryPrecision": "6", "f": "geojson"}
        if offset_deg:
            p["maxAllowableOffset"] = repr(offset_deg)
        out += [f for f in _req("POST", url, p).get("features", []) if f.get("geometry")]
    return out


def _valid(v):
    return isinstance(v, (int, float)) and v > -999


def category(stage, thresholds):
    if not _valid(stage):
        return None
    hit = None
    for c in CATS:
        t = thresholds.get(c)
        if _valid(t) and stage >= t:
            hit = c
    return hit


# ---------------------------------------------------------------- geometry encoding
def _enc_ring(ring):
    out, px, py = [], 0, 0
    for x, y in ring:
        ix, iy = round(x * SCALE), round(y * SCALE)
        if out and (ix, iy) == (px, py):
            continue
        out += [ix - px, iy - py]
        px, py = ix, iy
    return out


def _polygons(geoms):
    """GeoJSON Polygon / MultiPolygon geometries -> list of encoded polygons."""
    polys = []
    for g in geoms:
        if g["type"] == "Polygon":
            parts = [g["coordinates"]]
        elif g["type"] == "MultiPolygon":
            parts = g["coordinates"]
        else:
            continue
        for p in parts:
            rings = [_enc_ring(r) for r in p if len(r) >= 4]
            if rings:
                polys.append(rings)
    return polys


def _bbox(geoms):
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for i in c:
                walk(i)
    for g in geoms:
        walk(g["coordinates"])
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def _pad(b, km):
    dlat = km / 111.0
    dlon = km / (111.0 * math.cos(math.radians((b[1] + b[3]) / 2)))
    return (b[0] - dlon, b[1] - dlat, b[2] + dlon, b[3] + dlat)


# ---------------------------------------------------------------- one site
def build_site(lid, o):
    lid = lid.upper()
    offset = float(o.get("simplify_m", 5)) / 111_320
    gauge = _req("GET", f"{NWPS}/gauges/{lid}")
    try:
        stageflow = _req("GET", f"{NWPS}/gauges/{lid}/stageflow")
    except Exception:
        stageflow = {}
    cats = (gauge.get("flood") or {}).get("categories") or {}
    thresholds = {c: (cats.get(c) or {}).get("stage") for c in CATS}
    thresholds = {c: v for c, v in thresholds.items() if _valid(v)}
    obs = (gauge.get("status") or {}).get("observed") or {}
    obs_stage, obs_time = obs.get("primary"), obs.get("validTime")
    fc = [p for p in ((stageflow.get("forecast") or {}).get("data") or []) if _valid(p.get("primary"))]
    crest = max(fc, key=lambda p: p["primary"]) if fc else None

    layers, geo_all = {}, []
    meta = _req("GET", f"{ARCGIS}/{CATFIM}/FeatureServer/0/query",
                {"where": f"ahps_lid='{lid.lower()}'", "outFields": "mapped,status",
                 "returnGeometry": "false", "f": "json"}).get("features") or []
    mapped = bool(meta) and meta[0]["attributes"].get("mapped") == "yes"
    library = []  # (stage, category, layer id, is_interval)
    if mapped:
        where = f"ahps_lid='{lid.lower()}'"
        for cat in CATS:
            thr, intv = CATFIM_LAYERS[cat]
            feats = _query(CATFIM, thr, where, fields="stage", offset_deg=offset)
            if feats:
                layers[cat] = _polygons([f["geometry"] for f in feats])
                geo_all += [f["geometry"] for f in feats]
                library += [(float(f["properties"]["stage"]), cat, thr, False) for f in feats if f["properties"].get("stage") is not None]
            # interval stages: attributes only; geometry fetched below just for the stages we need
            for f in _query(CATFIM, intv, where, fields="interval_stage", geometry=False):
                s = f["properties"].get("interval_stage")
                if s is not None:
                    library.append((float(s), cat, intv, True))
        library.sort()

    def mapped_extent(stage):
        """Polygons for the library stage at or just below `stage`, and that stage."""
        if not _valid(stage) or not library:
            return None, None
        below = [e for e in library if e[0] <= stage]
        if not below:
            return None, None
        s, cat, layer, is_int = below[-1]
        field = "interval_stage" if is_int else "stage"
        feats = _query(CATFIM, layer, f"ahps_lid='{lid.lower()}' AND {field}={s}", fields=field, offset_deg=offset)
        return _polygons([f["geometry"] for f in feats]), s

    def stage_info(stage, when):
        if not _valid(stage):
            return None
        polys, at = mapped_extent(stage)
        info = {"stage": round(stage, 2), "time": when, "category": category(stage, thresholds)}
        if polys:
            info["mapped_stage"] = at
            if stage > library[-1][0]:
                info["note"] = "Above the highest mapped stage; the real extent is likely larger."
            elif stage - at > 1.0:
                info["note"] = f"No mapping between {at:g} ft and the next stage; the real extent is likely larger."
        return info, polys

    observed = crest_info = None
    r = stage_info(obs_stage, obs_time)
    if r:
        observed, polys = r
        if polys:
            layers["observed"] = polys
    if crest:
        r = stage_info(crest["primary"], crest.get("validTime"))
        if r:
            crest_info, polys = r
            crest_info["issued"] = (stageflow.get("forecast") or {}).get("issuedTime")
            if polys:
                layers["crest"] = polys

    lat, lon = gauge["latitude"], gauge["longitude"]
    b = _bbox(geo_all)
    aoi = _pad(b, float(o.get("aoi_pad_km", 1.0))) if b else _pad((lon, lat, lon, lat), float(o.get("fallback_radius_km", 8)))
    refs = {}
    for key, service in FORECASTS.items():
        if key not in o.get("forecast_products", list(FORECASTS)):
            continue
        feats = _query(service, 0, bbox=aoi, fields="reference_time", offset_deg=offset)
        if feats:
            layers[key] = _polygons([f["geometry"] for f in feats])
            refs[key] = feats[0]["properties"].get("reference_time")

    summary = {
        "lid": lid, "name": gauge.get("name") or lid, "lat": lat, "lon": lon,
        "bbox": [round(v, 5) for v in aoi], "mapped": mapped, "thresholds": thresholds,
        "observed": observed, "crest": crest_info, "forecast_reference": refs,
        "layers": sorted(layers), "file": f"{lid}.json",
        "hydrograph": f"https://water.noaa.gov/gauges/{lid.lower()}",
    }
    return summary, {"lid": lid, "scale": SCALE, "layers": layers}


def fetch(ctx):
    o = ctx.options or {}
    sites = [s.upper() for s in o.get("sites", [])]
    if not sites:
        raise RuntimeError("no sites configured")
    results, failures = [], []
    with ThreadPoolExecutor(int(o.get("connections", 4))) as ex:
        futs = {ex.submit(build_site, s, o): s for s in sites}
        for fut, lid in futs.items():
            try:
                summary, polys = fut.result()
                ctx.save_bytes(summary["file"], (json.dumps(polys, separators=(",", ":")) + "\n").encode())
                results.append(summary)
                print(f"  {lid}: {', '.join(summary['layers']) or 'no layers'}")
            except Exception as e:  # keep the other sites if one fails
                failures.append(f"{lid}: {e}")
                print(f"  {lid} failed: {e}")
    if not results:
        raise RuntimeError("all flood sites failed: " + "; ".join(failures))
    results.sort(key=lambda s: s["name"])
    ctx.save_json("latest.json", {
        "source": "NOAA/NWS OWP flood inundation mapping (CatFIM, RFC and NWM) and NWPS gauges",
        "updated": ctx.run_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sites": results,
    })
    if failures:
        print("  some sites failed: " + "; ".join(failures))
