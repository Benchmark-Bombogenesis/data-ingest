"""Refresh config/color-tables.json from the color-tables repo's dist/color-tables.json.

  python tools/update_color_tables.py                 from ../color-tables (a checkout beside this one)
  python tools/update_color_tables.py PATH            from a checkout or a color-tables.json file
  python tools/update_color_tables.py --github        from GitHub main, with the gh CLI (repo is private)

Commit the changed file afterwards.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "config" / "color-tables.json"
REPO = "Benchmark-Bombogenesis/color-tables"


def main(argv):
    if argv and argv[0] == "--github":
        text = subprocess.run(["gh", "api", f"repos/{REPO}/contents/dist/color-tables.json",
                               "-H", "Accept: application/vnd.github.raw"],
                              check=True, capture_output=True, text=True).stdout
        src = f"github.com/{REPO}"
    else:
        p = Path(argv[0]) if argv else ROOT.parent / "color-tables"
        if p.is_dir():
            p = p / "dist" / "color-tables.json"
        if not p.is_file():
            sys.exit(f"{p} not found: pass a color-tables checkout, or --github")
        text, src = p.read_text(encoding="utf-8"), str(p)
    data = json.loads(text)
    if not isinstance(data.get("tables"), dict):
        sys.exit(f"{src} has no tables")
    old = DEST.read_text(encoding="utf-8") if DEST.exists() else None
    if old == text:
        print(f"{DEST.relative_to(ROOT)} is already current (version {data.get('version')})")
        return
    DEST.write_text(text, encoding="utf-8", newline="\n")
    print(f"updated {DEST.relative_to(ROOT)} from {src}: {len(data['tables'])} tables, version {data.get('version')}")


if __name__ == "__main__":
    main(sys.argv[1:])
