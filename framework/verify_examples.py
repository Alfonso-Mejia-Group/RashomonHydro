"""Do the worked examples still hold together? Fast, no model fitting.

    python framework/verify_examples.py

`rashomon.cli` proves the framework runs, and takes hours. This proves
the parts still CONNECT, and takes seconds: every manifest validates, every
adapter satisfies the protocol, every metric and model plugin resolves, and
every feature group names columns that exist.

The split matters. A broken plugin path should not need a full sweep to
surface -- that is the failure this project has repeatedly paid for, and the
whole reason manifest validation is eager.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rashomon import manifest as mf          # noqa: E402
from rashomon import registry as reg         # noqa: E402

EXAMPLES = [
    ROOT / "framework" / "examples" / "guntersville.yaml",
    ROOT / "framework" / "examples" / "building" / "building.yaml",
    ROOT / "framework" / "examples" / "appliances" / "appliances.yaml",
]

#: Adapters that read files this repository may not carry. Their absence is
#: reported, not treated as a failure: a user without the reservoir CSVs
#: should still be able to verify the framework on the example that ships.
OPTIONAL_DATA = {
    "guntersville-taildeck",   # the reservoir CSVs may not be distributable
    "appliances-energy",       # fetched by its own fetch_data.py, not committed
}


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  {detail}" if detail else ""))
    return ok


def verify(path: Path) -> tuple[int, int]:
    print(f"\n=== {path.relative_to(ROOT)} ===")
    failures = 0
    skipped = 0

    try:
        man = mf.load(path)
    except mf.ManifestError as e:
        print(f"  FAIL  manifest does not validate\n{e}")
        return 1, 0
    check("manifest validates", True,
          f"{man.name}  axes={list(man.axis_names)}")

    # -- weights ----------------------------------------------------------- #
    total = sum(man.default_weights.values())
    failures += not check("axis weights sum to 1", abs(total - 1.0) < 1e-6,
                          f"{total:.4f}")

    # -- every metric resolves --------------------------------------------- #
    bad = []
    for spec in man.metrics:
        try:
            d = reg.resolve_metric(spec.plugin)
            if d["kind"] not in reg.METRIC_KINDS:
                bad.append(f"{spec.name}: odd kind {d['kind']!r}")
        except Exception as e:                           # noqa: BLE001
            bad.append(f"{spec.name}: {e}")
    failures += not check(f"all {len(man.metrics)} metrics resolve",
                          not bad, "; ".join(bad))

    # -- and every parameter it is given is one it can take ---------------- #
    #
    # Resolving a plugin says the name is real. It says nothing about the
    # arguments the manifest hands it, and for a long time nothing did:
    # every shipped manifest declared parameters that did not match the
    # signature they were declared on, and the mismatch was invisible
    # because the values never reached a call. Checking it here means a
    # manifest cannot ship in that state again.
    pbad = []
    for spec in man.metrics:
        try:
            pbad.extend(reg.metric_param_errors(spec.name, spec.plugin,
                                                spec.params))
        except Exception as e:                           # noqa: BLE001
            pbad.append(f"{spec.name}: {e}")
    declared = sum(1 for s in man.metrics if reg.metric_kwargs(s.params))
    failures += not check(
        f"metric parameters match their signatures",
        not pbad,
        "; ".join(pbad) if pbad
        else f"{declared} metric(s) declare parameters")

    custom = [s for s in man.metrics if not s.plugin.startswith("builtin:")]
    check("uses a non-builtin metric", True,
          f"{len(custom)} by import path" if custom else "none (builtins only)")

    # -- models ------------------------------------------------------------- #
    try:
        names = sorted({n for s in man.models for n in reg.resolve_models(s)})
        failures += not check("model providers resolve", bool(names),
                              f"{len(names)} families")
    except Exception as e:                               # noqa: BLE001
        failures += not check("model providers resolve", False, str(e))

    # -- reference ----------------------------------------------------------- #
    refspec = (man.reference or {}).get("plugin", "")
    if refspec and not refspec.startswith("builtin:"):
        try:
            reg._import_path(refspec)
            check("custom reference resolves", True, refspec)
        except Exception as e:                           # noqa: BLE001
            failures += not check("custom reference resolves", False, str(e))

    # -- adapter -------------------------------------------------------------- #
    try:
        src = reg.resolve_datasource(man.adapter, man.adapter_params)
    except (Exception, SystemExit) as e:                 # noqa: BLE001
        if man.name in OPTIONAL_DATA:
            print("  SKIP  adapter -- data not present here "
                  f"({type(e).__name__})")
            return failures, skipped + 1
        failures += not check("adapter imports", False, f"{man.adapter}: {e}")
        return failures, skipped
    missing = [m for m in ("load", "feature_groups", "describe")
               if not callable(getattr(src, m, None))]
    failures += not check("adapter satisfies the DataSource protocol",
                          not missing, f"missing {missing}" if missing else "")

    # -- the data itself ------------------------------------------------------ #
    try:
        frame = src.load()
    except (Exception, SystemExit) as e:                 # noqa: BLE001
        # SystemExit is the point. An adapter announces absent data by
        # raising it, so the CLI stops with a sentence instead of a
        # traceback -- but SystemExit derives from BaseException precisely
        # so that `except Exception` cannot swallow a process exit. This
        # handler's SKIP branch was therefore unreachable, and a checkout
        # without the reservoir CSVs died on the FIRST example and never
        # reached the two that do run. The message it died printing
        # recommends running them. Caught as a pair, not as BaseException:
        # a KeyboardInterrupt means stop, not "this example has no data".
        if man.name in OPTIONAL_DATA:
            print(f"  SKIP  load() -- data not present here ({type(e).__name__})")
            return failures, skipped + 1
        failures += not check("adapter load()", False, str(e))
        return failures, skipped

    date_col = "timestamp" if "timestamp" in frame.columns else "date"
    failures += not check("frame has a timestamp column",
                          date_col in frame.columns, date_col)
    failures += not check("frame has the manifest's target",
                          man.target in frame.columns,
                          f"{man.target} in {len(frame):,} rows")

    groups = src.feature_groups()
    absent = {g: [c for c in cols if c not in frame.columns]
              for g, cols in groups.items()}
    absent = {g: c for g, c in absent.items() if c}
    failures += not check(f"all {len(groups)} feature groups name real columns",
                          not absent, str(absent) if absent else "")

    desc = src.describe()
    failures += not check("describe() reports a licence",
                          "licence" in desc, str(desc.get("licence", ""))[:60])
    return failures, skipped


def main() -> int:
    total_fail = total_skip = 0
    for p in EXAMPLES:
        try:
            f, s = verify(p)
        except (Exception, SystemExit) as e:             # noqa: BLE001
            # Belt and braces. The handlers inside `verify` turn absent data
            # into a SKIP; anything that still escapes is a real problem,
            # and it is reported against the example that caused it rather
            # than silently costing us the examples after it.
            print(f"  FAIL  verification raised {type(e).__name__}: "
                  f"{str(e).splitlines()[0] if str(e) else ''}")
            f, s = 1, 0
        total_fail += f
        total_skip += s

    print()
    if total_fail:
        print(f"FAIL -- {total_fail} problem(s) across {len(EXAMPLES)} examples")
        return 1
    note = f" ({total_skip} skipped: data not present)" if total_skip else ""
    print(f"PASS -- {len(EXAMPLES)} examples hold together{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
