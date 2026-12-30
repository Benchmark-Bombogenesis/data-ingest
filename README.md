# data-ingest

Scheduled data ingest for Benchmark Bombogenesis. Each source has its own schedule.

## How it works

- `config/sources.yaml` lists every source and its cron schedule (UTC).
- A GitHub Actions workflow wakes every 15 minutes, runs any source whose scheduled time has passed since its last successful run, and commits the results to `data/<source>/`.
- Because it compares against the last success rather than the current minute, a late or skipped Actions run catches up on the next wake-up instead of missing the slot.
- `data/_state.json` records the last success and last error for each source, and when each output file was written.
- Every run deletes output files written more than `retention_hours` ago (default 24), so a source that stops updating never serves stale data.

## Sources

| Source | Schedule (UTC) | Output in `data/<source>/` |
|---|---|---|
| `nws-alerts-vt` | hourly | `latest.json` (active NWS alerts, VT) |
| `mrms-qpe` | hourly at :10 | `qpe_01h.png` … `qpe_72h.png` + `latest.json`: MRMS multi-sensor accumulated precip for 1, 3, 6, 12, 24, 48 and 72 h |
| `mrms-refl` | every 15 min | `grid_shsr.json` + `grid_ptype.json` + `latest.json`: MRMS Seamless Hybrid Scan Reflectivity (dBZ, half-dBZ steps) and surface precipitation type from PrecipFlag (0 rain, 2 snow; PrecipFlag has no mix), only where precipitation reaches the ground, sampled to 0.03° (no PNG) |
| `rtma` | hourly at :55 | `temp.png`, `dewpoint.png`, `wind.png`, `gust.png`, `pressure.png`, `visibility.png` + `latest.json`: RTMA 2.5 km surface analysis |
| `flood-fim` | every 3 h at :40 | `latest.json` (every river gauge: flood stages, observed stage, RFC crest, category) + `<LID>.json` (that gauge's flood extents as compact polygons) |
| `ecmwf-aifs` | 01:30, 07:30, 13:30, 19:30 | `latest.json`: newest ECMWF AIFS Single 0.25° run as a compact data grid (see below) |
| `nbm` | 02:50, 08:50, 14:50, 20:50 | `latest.json` + `step_f<HHH>.json`: newest NBM 2.5 km run (01/07/13/19z) at 0.05°, one compact data grid per forecast step (see below) |
| `nbm-snow` | 03:05, 09:05, 15:05, 21:05 | `latest.json` + `snow_<DD>h_f<EEE>.json`: every NBM snowfall percentile and probability, for every 1, 6, 24, 48 and 72 h window of the newest 01/07/13/19z run (see below) |
| `wpc-snow` | hourly at :25 | Same layout, for every WPC snowfall percentile and probability (6, 12, 24, 36, 48, 66 and 72 h windows) of the 00/06/12/18z issues |
| `hrrr` | 02:15, 08:15, 14:15, 20:15 | `latest.json` + `step_f<HHH>.json`: newest HRRR 3 km 00/06/12/18z run to 48 h at 0.05°, one compact data grid per forecast hour, plus the max-gust layer and precip type (see below) |
| `rrfs` | 03:45, 09:45, 15:45, 21:45 | Same as `hrrr`, for the newest RRFS v1 3 km 00/06/12/18z run to 84 h |

**Number grids.** `rtma` and `mrms-qpe` also write `grid_<field>.json` / `grid_<period>.json` next to each PNG (named in `latest.json` as `grid`): the same data as compact integers, averaged to `grid_step` x `res` degrees (default 2, about 5 km for RTMA and 4 km for MRMS), so map readers like bombogenesis can colour it themselves and read values anywhere.

**Model grids (`ecmwf-aifs`).** Model sources are data only, with no images. They download just the fields they need with HTTP byte ranges, crop to the region in `config/sources.yaml`, and save one compact JSON grid per run that the bombogenesis map reader draws. Each value is stored as an integer; divide by the field's `scale` to get real units. Grids run row by row from the north edge, west to east. `latest.json` also carries `legends`: the colour tables from the ecmwf-aifs repo (the WSI total-precip table for `qpf6` / `qpf_total`, and the rain / mix / snow tables for `ptype`, with each dBZ step given as a `qpf6` amount), so the map can use the same colours as the KMZ files. ECMWF data is CC BY 4.0: graphics must credit ECMWF.

**Split steps (`nbm`, `hrrr`, `rrfs`).** The same grid layout, but one file per output step so a page loads only the step it shows. `latest.json` holds the run, `grid`, `fields` (units and `scale`) and `steps`, each with `hour`, `valid`, `file` and `fields` (the fields that step has; past 48 h only precipitation). `step_f<HHH>.json` holds that step's `run`, `hour`, `valid`, `grid` and one integer array per field. Step files are named by forecast hour and overwritten each run. At 0.05° each is about 0.3-1.4 MB for NBM (about 40 MB a run) and about 2 MB for HRRR and RRFS (about 95 MB and 170 MB a run). For HRRR and RRFS, `latest.json` also carries the `gust_max` layer.

**Max gust (`hrrr`, `rrfs`).** HRRR and RRFS only carry an instantaneous surface gust each hour, so every hourly file is read and the highest value so far is kept. Each step's `gust_max` field is the max gust from hour 1 up to that step, so the last step covers the whole run. The whole-run max is also written as its own layer: `gust_max.png` (0.025°, transparent, north-up lat/lon) and `grid_gust_max.json`, described under `gust_max` in `latest.json` (bounds, period, legend, max, values at `points`). Steps are hourly out to the last forecast hour (48 h HRRR, 84 h RRFS).

**Precip type (`hrrr`, `rrfs`).** Each step's `ptype` is the main type of that step's `qpf6` (0 rain, 1 mix, 2 snow, the same codes as `ecmwf-aifs`). Every hour's precipitation is split by that hour's categorical flags (CRAIN, CSNOW, CFRZR, CICEP) and summed over the 6 h window: 70 % or more snow is snow, 70 % or more rain is rain, and anything else, or 20 % or more freezing rain / sleet, is mix. Where no flag was set in any hour (very light amounts), the 2 m temperature decides (34 °F or warmer rain, 30 °F or colder snow, mix between). The rules are in `ingest/sources/_cam.py`;

**Snowfall percentiles and probabilities (`nbm-snow`, `wpc-snow`).** One file per accumulation window, `snow_<DD>h_f<EEE>.json` (DD hours ending at forecast hour EEE of its `run`), in the same grid layout as `nbm` (native 0.025° for `nbm-snow`, about 0.6-13 MB a window and 1 GB a run; native 0.025° for `wpc-snow`, about 10 MB a window; each window file carries its own `grid`). Each holds `percentiles` (inches, `values` keyed by percentile, divide by `scale`) and `probabilities` (percent, keyed by threshold in inches; `comparison` is `>` for NBM and `>=` for WPC). `latest.json` lists every window (`windows`, and file names by length under `durations`) with its start, end, percentiles and thresholds, plus `legends`.

| | Windows | Percentiles | Probability thresholds |
|---|---|---|---|
| NBM (01/07/13/19z core files, to f125) | 1 h (to f048), 6, 24, 48, 72 h | 1, 5, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 95, 99 | 0.1" to 48" (8-11 per window) |
| WPC ([Probabilistic Precipitation Portal](https://ftp-wpc.ncep.noaa.gov/prob_precip_portal/co/)) | 6, 12, 24, 36, 48, 66, 72 h | 5, 10, 25, 50, 75, 90, 95 | 0.1, 1, 2, 4, 6, 8, 12, 18" |

WPC updates hourly, but only the 00/06/12/18z issues are used. Durations are published separately (72 h only at 00/12z, 66 h only at 06/18z), so each duration uses its newest complete synoptic issue. The portal lists only the 4 newest folders per duration, so `wpc-snow` checks hourly, downloads only durations with a new issue, and keeps the saved windows of a duration whose synoptic folder is no longer listed. Each window carries its own `run`, and `latest.json` has them all under `issues`. NBM windows end an hour before the synoptic time (f023, f047 ...), so an NBM window can start at hour -1.

**Colour tables.** `config/color-tables.json` is a copy of `dist/color-tables.json` from the [color-tables](https://github.com/Benchmark-Bombogenesis/color-tables) repo. That repo is private, so the scheduled workflow can't install the package. The snowfall sources take their `legends` from it: `wpc_snow_in` for percentiles (amounts) and `nbm_snow_probability_pct` for probabilities. After changing a table in color-tables, run `python tools/update_color_tables.py` (from a checkout beside this one, or `--github` with the gh CLI) and commit the copy.

**Wind colors.** The `rtma` `wind.png` and `gust.png`, `gust_max.png`, and the `legend` on the `wind10`, `gust10` and `gust_max` fields use the noaa-rrfs gust color table, `config/colortable_gust_mph.csv` (`from_mph,to_mph,red,green,blue,alpha`; values over 100 mph use the top bin).

The gridded sources crop to a bbox (default: Northeast US) and write
transparent north-up PNGs in plain lat/lon. Each `latest.json` gives the
image `bounds`, valid time, a color `legend`, min/max and values at the
configured `points`, so a web map can drop the PNG in as an image overlay:

```js
const m = await (await fetch(BASE + "/data/mrms-qpe/latest.json")).json();
const b = m.bounds, p = m.periods["24h"];
L.imageOverlay(BASE + "/data/mrms-qpe/" + p.image,
  [[b.south, b.west], [b.north, b.east]], {opacity: 0.8}).addTo(map);
```

(`BASE` is the R2 public URL with `/data` dropped from the paths above, or `https://raw.githubusercontent.com/Benchmark-Bombogenesis/data-ingest/main` without R2.)

## Publishing to Cloudflare R2

When the R2 settings below exist, every output file is uploaded to R2
(key `<source>/<file>`, e.g. `mrms-qpe/latest.json`) and **not** committed;
git only keeps `data/_state.json`. Without them, files are committed as before.

- Repository secrets: `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`
- Repository variable: `R2_BUCKET`
- On the bucket: a lifecycle rule deleting objects after 1 day. Files are
  overwritten each hour, so only a source that stops updating gets deleted.
- Public access via a custom domain (or the r2.dev URL for testing) and a
  CORS rule allowing GET from the portal's origin.

## Add a source

1. Create `ingest/sources/my_source.py` with a `fetch(ctx)` function. Use `ctx.options` for settings and `ctx.save_json(...)` or `ctx.save_bytes(...)` to write output.
2. Add it to `config/sources.yaml`:

   ```yaml
   my-source:
     module: my_source
     cron: "15 */6 * * *"   # every 6 hours at :15
     options: {}
   ```

## Run by hand

```bash
pip install -r requirements.txt
python -m ingest list               # sources and last run
python -m ingest due                # run whatever is due
python -m ingest run nws-alerts-vt  # run one now
```

On GitHub: Actions → ingest → Run workflow, optionally with source names.

## Notes

- This repo is **public**. Put API keys in repository secrets and read them from environment variables in the workflow. Never commit them.
- Committed output suits small files such as JSON and CSV. Large model output like GRIB should go to external storage, with only an index committed here.
- A daily `clean-history` workflow (07:23 UTC, or run it by hand) strips old copies of `data/` from git history and force-pushes `main`, keeping code history. This keeps the repo from growing and means deleted data really is gone. After it runs, re-clone or `git fetch && git reset --hard origin/main` any local copy.
- GitHub pauses scheduled workflows in public repos after 60 days without repository activity. The data commits count as activity.
