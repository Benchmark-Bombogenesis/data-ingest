"""Scheduled data ingest runner.

  python -m ingest due              run every enabled source whose schedule is due
  python -m ingest run <name>...    run named sources now, ignoring schedule
  python -m ingest list             show sources and when each last ran
  python -m ingest prune            delete output files older than the retention window

Every file a source writes is stamped in data/_state.json. Files whose stamp
is older than `retention_hours` (config/sources.yaml, default 24) are deleted
on every run, so nothing older than a day is ever served.
"""

import argparse
import importlib
import json
import mimetypes
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from croniter import croniter

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "sources.yaml"
DATA = ROOT / "data"
STATE = DATA / "_state.json"


@dataclass
class Context:
    name: str
    options: dict
    run_time: datetime
    written: dict = None

    @property
    def out_dir(self) -> Path:
        d = DATA / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_json(self, filename, obj):
        path = self.out_dir / filename
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        self._stamp(path)
        return path

    def save_bytes(self, filename, data: bytes):
        path = self.out_dir / filename
        path.write_bytes(data)
        self._stamp(path)
        return path

    def _stamp(self, path):
        if self.written is None:
            self.written = {}
        self.written[str(path.relative_to(DATA))] = self.run_time.isoformat()


def r2_client():
    """S3 client for Cloudflare R2 if the R2_* env vars are set, else None.

    With R2 configured, every output file is uploaded to the bucket and removed
    locally, so nothing but data/_state.json is committed to git. The bucket's
    1-day lifecycle rule handles the 24-hour retention there.
    """
    need = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
    if not all(os.environ.get(k) for k in need):
        return None
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def upload(client, written):
    """Upload written files to R2 (key = path under data/), then delete them locally."""
    bucket = os.environ["R2_BUCKET"]
    for rel in written or {}:
        path = DATA / rel
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        # JSON changes every run; images are referenced from it, so cache briefly.
        client.upload_file(str(path), bucket, rel, ExtraArgs={
            "ContentType": ctype, "CacheControl": "public, max-age=300"})
        path.unlink()
        print(f"  uploaded r2://{bucket}/{rel}")


def load_config():
    return yaml.safe_load(CONFIG.read_text()) or {}


def load_sources():
    return load_config().get("sources") or {}


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state):
    DATA.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def is_due(cron, last_run, now):
    """Due if a scheduled time has passed since the last successful run.

    Comparing against the most recent scheduled time (instead of "now matches
    the cron") keeps late or skipped GitHub runs from missing a slot.
    """
    prev = croniter(cron, now).get_prev(datetime)
    if last_run is None:
        return True
    return datetime.fromisoformat(last_run) < prev


def run_source(name, cfg, state, now, r2=None):
    ctx = Context(name=name, options=cfg.get("options") or {}, run_time=now)
    files = state.setdefault("_files", {})
    print(f"→ {name}")
    try:
        module = importlib.import_module(f"ingest.sources.{cfg['module']}")
        module.fetch(ctx)
        if r2:
            upload(r2, ctx.written)
            ctx.written = {}
    except Exception:
        if r2 and ctx.written:  # still publish what succeeded
            try:
                upload(r2, ctx.written)
                ctx.written = {}
            except Exception:
                traceback.print_exc()
        files.update(ctx.written or {})  # anything left locally is stamped
        traceback.print_exc()
        state.setdefault(name, {})["last_error"] = now.isoformat()
        print(f"✗ {name} failed")
        return False
    files.update(ctx.written or {})
    state[name] = {"last_success": now.isoformat()}
    print(f"✓ {name}")
    return True


def prune(state, now, hours):
    """Delete output files older than `hours`, plus any unstamped leftovers."""
    cutoff = now - timedelta(hours=hours)
    files = state.setdefault("_files", {})
    for rel, stamp in list(files.items()):
        if datetime.fromisoformat(stamp) < cutoff:
            (DATA / rel).unlink(missing_ok=True)
            del files[rel]
            print(f"pruned {rel} (written {stamp})")
    # Files no source has stamped (e.g. from before retention existed, or a
    # removed source) get one retention window from first sight, then go.
    for path in DATA.rglob("*"):
        if path.is_file() and path != STATE and not path.name.startswith("."):
            files.setdefault(str(path.relative_to(DATA)), now.isoformat())
    for d in sorted(DATA.iterdir()):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()


def main(argv=None):
    p = argparse.ArgumentParser(prog="ingest")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("due")
    r = sub.add_parser("run")
    r.add_argument("names", nargs="+")
    sub.add_parser("list")
    sub.add_parser("prune")
    args = p.parse_args(argv)

    config = load_config()
    sources = config.get("sources") or {}
    retention = float(config.get("retention_hours", 24))
    state = load_state()
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    if args.cmd == "list":
        for name, cfg in sources.items():
            last = state.get(name, {}).get("last_success", "never")
            flag = "" if cfg.get("enabled", True) else " (paused)"
            print(f"{name:30} {cfg['cron']:15} last: {last}{flag}")
        return 0

    if args.cmd == "prune":
        prune(state, now, retention)
        save_state(state)
        return 0

    if args.cmd == "run":
        unknown = [n for n in args.names if n not in sources]
        if unknown:
            print(f"Unknown source(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        todo = args.names
    else:
        todo = [n for n, c in sources.items()
                if c.get("enabled", True)
                and is_due(c["cron"], state.get(n, {}).get("last_success"), now)]

    r2 = r2_client()
    if r2:
        print(f"Publishing to R2 bucket {os.environ['R2_BUCKET']}")
    ok = all([run_source(n, sources[n], state, now, r2) for n in todo])
    if not todo:
        print("Nothing due.")
    prune(state, now, retention)
    save_state(state)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
