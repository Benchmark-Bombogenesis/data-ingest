"""WPC probabilistic snowfall: every percentile and exceedance probability, data only.

Source: the WPC Probabilistic Precipitation Portal, CONUS
(https://ftp-wpc.ncep.noaa.gov/prob_precip_portal/co/), the same files the noaa-wpc KMZ
script reads. WPC updates it every hour, but only the synoptic 00/06/12/18z issues are used
(option `issue_hours`). Each folder ppp_co_<DD>hr_<YYYYMMDDHH>/ holds one
issue's DD-hour windows (6, 12, 24, 36, 48, 66 and 72 h, ending at 00/06/12/18Z), one
GRIB2 file per field and window. The snowfall files are:

  ndfd_co_pw<DD>ip0p<PP>_<issue>f<EEE>.grib2   percentile PP (5, 10, 25, 50, 75, 90, 95)
  ndfd_co_pw<DD>ige<T>_<issue>f<EEE>.grib2     probability of >= T inches
                                               (0.1, 1, 2, 4, 6, 8, 12, 18)

For each duration in `durations` the newest complete synoptic folder is used. Durations
are published separately: 72 h windows come only with the 00/12z issues and 66 h only
with 06/18z, and the portal lists just the 4 newest folders of each duration, so a
synoptic folder drops off a few hours after it appears. The source therefore runs
hourly, downloads only durations whose issue changed, and keeps the windows it saved
before for a duration with no synoptic folder listed (with R2 on there are no local
copies to keep, so such a duration is left out until its next issue). Each window
records its own `run`. Every snowfall file is downloaded, resampled from the NDFD
Lambert grid to a plain lat/lon grid over `region`, and written in the layout described
in _snow.py:

  latest.json               catalog of windows, grid and legends (`run` = newest issue)
  snow_<DD>h_f<EEE>.json    one window: all percentiles (in) and probabilities (%)

Colours: see _snow.py (color-tables repo).

Options:
  region        {south, north, west, east}
  res           output grid spacing in degrees; changing it (or region) re-downloads each
                duration at its next listed issue (saved windows stay on the old grid until then)
  durations     window lengths in hours (any of 6, 12, 24, 36, 48, 66, 72)
  issue_hours   issue hours (UTC) to accept; default 0, 6, 12, 18
  lookback      how many folders per duration to walk back looking for a complete one
"""

import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser

import numpy as np

from . import _gridutil as g
from . import _snow
from .rtma import _lambert_lookup, _apply

BASE = "https://ftp-wpc.ncep.noaa.gov/prob_precip_portal/co/"
UTC = dt.timezone.utc

DEFAULTS = {
    "region": {"south": 39.5, "north": 48.5, "west": -78.0, "east": -65.0},
    "res": 0.025,
    "durations": [6, 12, 24, 36, 48, 66, 72],
    "issue_hours": [0, 6, 12, 18],
    "lookback": 4,
    "connections": 8,
}

PERCENTILES = (5, 10, 25, 50, 75, 90, 95)
THRESHOLDS = (0.1, 1, 2, 4, 6, 8, 12, 18)
FILE_RE = re.compile(r"^ndfd_co_pw(\d{2})i(ge|p)(\d+)p(\d+)_(\d{10})f(\d{3})\.grib2$")


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def links(url):
    p = _Links()
    p.feed(g.http_get(url, timeout=60).decode("utf-8", errors="replace"))
    return p.links


def parse(name):
    """(hours, end_hour, kind, value) for a pw snowfall file name, else None.

    kind "pct": value is the percentile; kind "prob": value is the threshold in inches.
    """
    m = FILE_RE.match(name)
    if not m:
        return None
    hours, kind, a, b, _, lead = m.groups()
    v = float(f"{int(a)}.{b}")
    if kind == "p":
        return int(hours), int(lead), "pct", int(round(v * 100))
    return int(hours), int(lead), "prob", round(v, 1)


def folder_windows(names):
    """{end_hour: {(kind, value): file name}} for a folder listing."""
    out = {}
    for n in names:
        p = parse(n)
        if p:
            out.setdefault(p[1], {})[(p[2], p[3])] = n
    return out


def complete(wins, older_last=None):
    """Every window has all 15 snowfall files, the windows are evenly spaced (6 h, or 12 h
    for 48 h windows) with none missing, and the folder reaches as far ahead as the
    previous issue, so a folder that is still being uploaded is not used."""
    if not wins:
        return False
    want = {("pct", p) for p in PERCENTILES} | {("prob", t) for t in THRESHOLDS}
    if any(not want <= set(f) for f in wins.values()):
        return False
    ends = sorted(wins)
    if len({b - a for a, b in zip(ends, ends[1:])}) > 1:
        return False
    return older_last is None or ends[-1] >= older_last


def pick(hours, folders, issue_hours, lookback):
    """Newest complete folder for one duration: (issue datetime, folder url, windows)."""
    mine = sorted((s for d, s in folders if d == hours), reverse=True)
    mine = [s for s in mine if int(s[-2:]) in issue_hours]
    listings = {}
    for i, stamp in enumerate(mine[:lookback]):
        url = f"{BASE}ppp_co_{hours:02d}hr_{stamp}/"
        if stamp not in listings:
            listings[stamp] = folder_windows(links(url))
        wins = listings[stamp]
        older_last = None
        if i + 1 < len(mine):
            older = mine[i + 1]
            if older not in listings:
                listings[older] = folder_windows(links(f"{BASE}ppp_co_{hours:02d}hr_{older}/"))
            ow = listings[older]
            if ow:
                # the older issue's last window, as a lead from this issue's time
                older_last = max(ow) - _hours_between(older, stamp)
        if complete(wins, older_last):
            return dt.datetime.strptime(stamp, "%Y%m%d%H"), url, wins
        print(f"  {hours} h: skipping incomplete issue {stamp}")
    return None


def _hours_between(a, b):
    ta, tb = (dt.datetime.strptime(s, "%Y%m%d%H") for s in (a, b))
    return int((tb - ta).total_seconds() // 3600)


def fetch(ctx):
    o = {**DEFAULTS, **(ctx.options or {})}
    region = {**DEFAULTS["region"], **(o.get("region") or {})}
    durations = sorted({int(d) for d in o["durations"]})
    issue_hours = {int(h) for h in o["issue_hours"]}

    folders = []
    for href in links(BASE):
        m = re.fullmatch(r"ppp_co_(\d{2})hr_(\d{10})", href.rstrip("/").split("/")[-1])
        if m:
            folders.append((int(m.group(1)), m.group(2)))

    old = {}
    latest = ctx.out_dir / "latest.json"
    if latest.exists():
        try:
            old = json.loads(latest.read_text())
        except ValueError:
            pass
    old_issues = old.get("issues") or {}

    res = float(o["res"])
    lats, lons = g.target_grid(region, res)
    grid = _snow.grid_meta(lats, lons, res)
    # region or res changed: each duration is downloaded again on the new grid as soon as an
    # issue of it is listed; until then its saved windows stay on the old grid (every window
    # file carries its own grid), so no duration drops off the map in between
    regrid = bool(old) and old.get("grid") != grid
    if regrid:
        print("  grid changed; saved windows kept on the old grid until each duration is re-downloaded")

    # per duration: download its newest synoptic issue, or keep what was saved before when
    # that issue is already saved or no synoptic folder of that duration is listed any more
    fresh, kept, issues = {}, [], {}
    for hours in durations:
        p = pick(hours, folders, issue_hours, int(o["lookback"]))
        prev = [w for w in old.get("windows", []) if w["hours"] == hours]
        have = bool(prev) and str(hours) in old_issues and all((ctx.out_dir / w["file"]).exists() for w in prev)
        if p is not None and not (have and not regrid and old_issues[str(hours)] == _snow.iso(p[0])):
            fresh[hours] = p
            issues[hours] = _snow.iso(p[0])
        elif have:
            kept += prev
            issues[hours] = old_issues[str(hours)]
            if p is None:
                print(f"  {hours} h: no synoptic issue listed; keeping {issues[hours]}")
        else:
            print(f"  {hours} h: no complete synoptic issue found")
    if not issues:
        raise RuntimeError(f"no complete WPC snowfall issue at {sorted(issue_hours)}z for any duration")
    print("  issues: " + ", ".join(f"{h} h {t}" + ("" if h in fresh else " (saved)") for h, t in issues.items()))
    if not fresh:
        print("  nothing new - already saved")
        return

    jobs = []
    for hours, (issue, url, wins) in fresh.items():
        for end, files in wins.items():
            for (kind, val), name in files.items():
                jobs.append(((hours, end, kind, val), url + name))
    print(f"  {len(jobs)} snowfall percentile/probability files")

    lookup = None

    def work(job):
        nonlocal lookup
        (hours, end, kind, val), url = job
        msg, vals = g.open_grib_bytes(g.http_get(url))[0]
        lk = lookup or _lambert_lookup(msg, lats, lons, vals.shape)
        lookup = lk
        v = _apply(lk, vals)
        if kind == "pct":
            v = np.maximum(v, 0) * _snow.M_TO_IN          # metres -> inches
        else:
            v = np.clip(v, 0, 1) * 100                     # fraction -> percent
        return job[0], v

    with ThreadPoolExecutor(int(o["connections"])) as ex:
        results = list(ex.map(work, jobs))

    windows = {}
    for (hours, end, kind, val), v in results:
        w = windows.setdefault((hours, end), {"pct": {}, "prob": {}})
        w[kind][val] = v

    model = "NOAA/NWS Weather Prediction Center probabilistic snowfall (PWPF) 2.5 km"
    attribution = "NOAA/NWS Weather Prediction Center"
    catalog = list(kept)
    for (hours, end), w in sorted(windows.items()):
        issue = fresh[hours][0]
        head = _snow.header(model, attribution, issue, grid)
        catalog.append(_snow.write_window(ctx, head, issue, end - hours, end, w["pct"], w["prob"],
                                          exceed="at least"))
    newest = dt.datetime.strptime(max(issues.values()), "%Y-%m-%dT%H:%MZ")
    head = _snow.header(model, attribution, newest, grid, issues={str(h): t for h, t in issues.items()})
    path = _snow.write_catalog(ctx, head, catalog)
    total = sum((ctx.out_dir / c["file"]).stat().st_size for c in catalog if (ctx.out_dir / c["file"]).exists())
    print(f"  wrote {path.name} + {len(catalog)} window files "
          f"({grid['ny']}x{grid['nx']} grid, {total / 1e6:.1f} MB)")
