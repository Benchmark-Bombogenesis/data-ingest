"""Scheduled data ingest runner.

  python -m ingest due              run every enabled source whose schedule is due
  python -m ingest run <name>...    run named sources now, ignoring schedule
  python -m ingest list             show sources and when each last ran
"""

import argparse
import importlib
import json
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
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

    @property
    def out_dir(self) -> Path:
        d = DATA / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_json(self, filename, obj):
        path = self.out_dir / filename
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        return path

    def save_bytes(self, filename, data: bytes):
        path = self.out_dir / filename
        path.write_bytes(data)
        return path


def load_sources():
    return yaml.safe_load(CONFIG.read_text()).get("sources") or {}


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


def run_source(name, cfg, state, now):
    ctx = Context(name=name, options=cfg.get("options") or {}, run_time=now)
    print(f"→ {name}")
    try:
        module = importlib.import_module(f"ingest.sources.{cfg['module']}")
        module.fetch(ctx)
    except Exception:
        traceback.print_exc()
        state.setdefault(name, {})["last_error"] = now.isoformat()
        print(f"✗ {name} failed")
        return False
    state[name] = {"last_success": now.isoformat()}
    print(f"✓ {name}")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="ingest")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("due")
    r = sub.add_parser("run")
    r.add_argument("names", nargs="+")
    sub.add_parser("list")
    args = p.parse_args(argv)

    sources = load_sources()
    state = load_state()
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    if args.cmd == "list":
        for name, cfg in sources.items():
            last = state.get(name, {}).get("last_success", "never")
            flag = "" if cfg.get("enabled", True) else " (paused)"
            print(f"{name:30} {cfg['cron']:15} last: {last}{flag}")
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

    if not todo:
        print("Nothing due.")
        return 0

    ok = all([run_source(n, sources[n], state, now) for n in todo])
    save_state(state)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
