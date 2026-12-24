# data-ingest

Scheduled data ingest for Benchmark Bombogenesis. Each source has its own schedule.

## How it works

- `config/sources.yaml` lists every source and its cron schedule (UTC).
- A GitHub Actions workflow wakes every 15 minutes, runs any source whose scheduled time has passed since its last successful run, and commits the results to `data/<source>/`.
- Because it compares against the last success rather than the current minute, a late or skipped Actions run catches up on the next wake-up instead of missing the slot.
- `data/_state.json` records the last success and last error for each source.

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
- GitHub pauses scheduled workflows in public repos after 60 days without repository activity. The data commits count as activity.

## Sources

| Source | Output | Schedule |
|---|---|---|
| `nws-alerts-vt` | `data/nws-alerts-vt/latest.json` | hourly |
| `ecmwf-aifs` | `data/ecmwf-aifs/latest.json` | checks hourly, downloads only when a new run is out |

Model sources are data only: no images or KMZ. They download the fields they need with HTTP byte ranges, crop to the region in `config/sources.yaml`, and save one compact JSON grid per model that the bombogenesis map reader draws. Each value is stored as an integer; divide by the field's `scale` to get real units. Grids run row by row from the north edge, west to east.

ECMWF data is CC BY 4.0: graphics must credit ECMWF.
