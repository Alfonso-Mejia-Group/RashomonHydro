"""Does the manifest path describe the SAME bench as the hardcoded one?

A generalisation that quietly changes the configuration is worse than no
generalisation, because the results move and nobody knows why. This compares
the manifest's view against `guntersville.taxonomy` and
`scripts/11_export_dashboard_data.py` field by field, and fails loudly on any
difference.

Run:  python framework/verify_equivalence.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from framework import manifest as mf          # noqa: E402
from framework import registry as reg         # noqa: E402
from guntersville import taxonomy as tx       # noqa: E402


def _hardcoded_windows() -> dict:
    """The dates as the export script actually has them."""
    src = (ROOT / "scripts" / "11_export_dashboard_data.py").read_text(encoding="utf8")
    out = {}
    for key, var in (("train_end", "SELECT_START"), ("select_end", "TEST_START"),
                     ("test_end", "TEST_END")):
        m = re.search(rf'^{var} *= *pd\.Timestamp\("([\d-]+)"', src, re.M)
        if m:
            out[key] = m.group(1)
    return out


def main() -> int:
    man = mf.load(ROOT / "framework" / "examples" / "guntersville.yaml")
    problems: list[str] = []

    print(f"manifest: {man.name}")
    print(f"  target {man.target} ({man.units})  tz {man.timezone}")
    print()

    # --- axes ------------------------------------------------------------- #
    if man.axis_names != tx.AXES:
        problems.append(f"axes differ: manifest {man.axis_names} vs "
                        f"taxonomy {tx.AXES}")
    print(f"axes            manifest {list(man.axis_names)}")
    print(f"                taxonomy {list(tx.AXES)}   "
          f"{'MATCH' if man.axis_names == tx.AXES else 'DIFFER'}")

    # --- metrics ---------------------------------------------------------- #
    hard = {m.name: m for m in tx.METRICS}
    soft = {m.name: m for m in man.metrics}
    missing = sorted(set(hard) - set(soft))
    extra = sorted(set(soft) - set(hard))
    if missing:
        problems.append(f"metrics missing from the manifest: {missing}")
    if extra:
        problems.append(f"metrics in the manifest but not the framework: {extra}")

    print(f"\nmetrics         {len(soft)} in manifest, {len(hard)} in taxonomy")
    print(f"  {'name':<24}{'axis':<18}{'hib':<6}{'native':<8}kind")
    for name in sorted(set(hard) & set(soft)):
        h, s = hard[name], soft[name]
        d = reg.resolve_metric(s.plugin)
        row_bad = []
        if h.axis != s.axis:
            row_bad.append(f"axis {h.axis}!={s.axis}")
        if h.higher_is_better != s.higher_is_better:
            row_bad.append(f"hib {h.higher_is_better}!={s.higher_is_better}")
        if h.native_unit_interval != s.native_unit_interval:
            row_bad.append(f"native {h.native_unit_interval}!="
                           f"{s.native_unit_interval}")
        flag = "  <-- " + "; ".join(row_bad) if row_bad else ""
        if row_bad:
            problems.append(f"metric {name}: " + "; ".join(row_bad))
        print(f"  {name:<24}{s.axis:<18}{str(s.higher_is_better):<6}"
              f"{str(s.native_unit_interval):<8}{d['kind']}{flag}")

    # --- models ----------------------------------------------------------- #
    from guntersville import repository as repo
    hard_models = sorted(c.name for c in repo.build_repository())
    soft_models = sorted({n for s in man.models for n in reg.resolve_models(s)})
    if hard_models != soft_models:
        problems.append(f"model sets differ:\n      repository {hard_models}\n"
                        f"      manifest   {soft_models}")
    print(f"\nmodels          {len(soft_models)} via manifest, "
          f"{len(hard_models)} in repository   "
          f"{'MATCH' if hard_models == soft_models else 'DIFFER'}")

    # --- windows ---------------------------------------------------------- #
    hw = _hardcoded_windows()
    mw = {"train_end": man.windows.train_end,
          "select_end": man.windows.select_end,
          "test_end": man.windows.test_end}
    print(f"\nwindows         manifest  {mw}")
    print(f"                script   {hw}   "
          f"{'MATCH' if hw == mw else 'DIFFER'}")
    if hw and hw != mw:
        problems.append(f"windows differ: script {hw} vs manifest {mw}")

    # --- transformations --------------------------------------------------- #
    from guntersville import config as cfg
    t = man.transformations
    gap = t.get("interpolation_max_gap_hours")
    if gap is not None and gap != cfg.INTERP_MAXGAP:
        problems.append(f"interpolation gap: manifest {gap} vs "
                        f"cfg.INTERP_MAXGAP {cfg.INTERP_MAXGAP}")
    print(f"\ntransformations ma={t.get('moving_average_hours')} "
          f"align={t.get('alignment')} gap={gap}h "
          f"(cfg.INTERP_MAXGAP={cfg.INTERP_MAXGAP})")

    # --- verdict ----------------------------------------------------------- #
    print()
    if problems:
        print(f"FAIL -- {len(problems)} difference(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("PASS -- the manifest describes the same bench as the hardcoded path.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
