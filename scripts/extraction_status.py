"""Progress report for the running GFS/GDAS extractions."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guntersville import config as cfg

# 4 cycles/day from 2021-01-01 to 2024-12-31, times 3 variables.
EXPECTED_CYCLES = 5844
EXPECTED_FILES = EXPECTED_CYCLES * 3

print(f"{'model':6s} {'files':>8s} {'of':>8s} {'pct':>7s}   {'newest cycle':>16s}")
print("-" * 58)
for model in ("gdas", "gfs"):
    root = cfg.WEATHER_DIR / model
    if not root.exists():
        print(f"{model:6s} {'not started':>8s}")
        continue
    files = list(root.rglob("*.parquet"))
    newest = max((p.stat().st_mtime for p in files), default=0)
    # cycle dir name is the parent of data.parquet
    cycles = sorted({p.parent.name for p in files})
    pct = 100 * len(files) / EXPECTED_FILES
    age = f"{(time.time()-newest)/60:.0f} min ago" if newest else "-"
    print(f"{model:6s} {len(files):8d} {EXPECTED_FILES:8d} {pct:6.1f}%   "
          f"{(cycles[-1] if cycles else '-'):>16s}  (last write {age})")

for name in ("logs_gdas_extract.log", "logs_gfs_extract.log"):
    p = cfg.PROJECT_ROOT / name
    if p.exists():
        wrote = sum(1 for line in p.open(encoding="utf8", errors="replace") if "Wrote" in line)
        fails = sum(1 for line in p.open(encoding="utf8", errors="replace")
                    if "not available" in line or "Traceback" in line)
        print(f"\n{name}: {wrote} writes, {fails} unavailable/errors, "
              f"{p.stat().st_size/1e6:.1f} MB")
