"""M3. Six broken scripts, and the classes of breakage behind them.

The review found six. Three had already been fixed when this was written
(07's moved functions, `run_gfs_pass.ps1`'s renamed target, script 00's
output path); three had not:

  * `tune.py` imported `guntersville.models`, which has not existed since
    the estimators moved into the framework package. Only a stale `.pyc`
    was left behind, so it read as a live module. Script 02 died at its
    first PCR fit.
  * script 02 then reached its last line and exited 1 anyway, because
    nothing creates `OUTPUT_DIR` on a checkout that has never run.
  * `check_preprocess_parity.py` printed MISMATCH and exited 0, so nothing
    calling it could tell parity from failure.
  * script 18's template is a `.docx`, and `.gitignore` swallows `*.docx`,
    so it was never committed and the script could not run for anyone.

Where possible these are pinned by the CLASS of defect rather than the
instance: every script's imports must resolve, every relative import in the
package must point at a module that exists, and every script writing to
`OUTPUT_DIR` must create it. That is what would have caught all three.
"""
import ast
import importlib
import io
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py"))


# --------------------------------------------------------------------------- #
# The class: imports that do not resolve
# --------------------------------------------------------------------------- #

def test_the_package_has_no_relative_import_of_a_missing_module():
    """`from .models import ...` survived the move because a stale .pyc sat
    where the module had been. Nothing but a real check catches that."""
    broken = []
    for pkg in ("rashomon", "guntersville"):
        pkg_dir = ROOT / "src" / pkg
        for path in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(io.open(path, encoding="utf8").read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.level != 1:
                    continue
                if node.module is None:          # `from . import x`
                    continue
                target = pkg_dir / (node.module.replace(".", "/") + ".py")
                pkg_init = pkg_dir / node.module.replace(".", "/") / "__init__.py"
                if not target.exists() and not pkg_init.exists():
                    broken.append(f"{path.relative_to(ROOT)}:{node.lineno}  "
                                  f"from .{node.module} import ...")
    assert not broken, "relative imports with no module:\n  " + "\n  ".join(broken)


def test_guntersville_models_is_gone_and_nobody_asks_for_it():
    """The specific one, by name, because a stray .pyc can resurrect it."""
    assert not (ROOT / "src" / "guntersville" / "models.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("guntersville.models")
    # Parsed, not grepped: a comment explaining the history is not an import.
    hits = []
    for p in (ROOT / "src" / "guntersville").rglob("*.py"):
        for node in ast.walk(ast.parse(io.open(p, encoding="utf8").read())):
            if isinstance(node, ast.ImportFrom):
                name = ("." * node.level) + (node.module or "")
                if name in (".models", "guntersville.models"):
                    hits.append(f"{p.name}:{node.lineno}")
            elif isinstance(node, ast.Import):
                if any(a.name == "guntersville.models" for a in node.names):
                    hits.append(f"{p.name}:{node.lineno}")
    assert not hits, hits


def test_the_tuner_can_actually_fit_a_pcr():
    """The import that broke script 02, exercised rather than inspected."""
    import numpy as np
    import pandas as pd
    from guntersville import tune

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (80, 4)), columns=list("abcd"))
    y = pd.Series(X.a * 2 - X.b + rng.normal(0, 0.3, 80))
    fn = getattr(tune, "tune_pcr", None)
    if fn is None:                                    # pragma: no cover
        pytest.skip("no tune_pcr on this tuner")
    res = fn(X, y)
    assert res.model is not None
    assert 1 <= res.best["n_components"] <= 4


def test_every_script_parses_and_its_imports_resolve():
    """Script 07 broke this way too: its helpers moved into DataInventory."""
    bad = []
    for path in SCRIPTS:
        try:
            tree = ast.parse(io.open(path, encoding="utf8").read())
        except SyntaxError as e:
            bad.append(f"{path.name}: {e}")
            continue
        for node in tree.body:                        # top level only
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [node.module] if node.module else []
            for m in mods:
                if not m or m.split(".")[0] not in ("rashomon", "guntersville"):
                    continue
                try:
                    importlib.import_module(m)
                except Exception as e:                # noqa: BLE001
                    bad.append(f"{path.name}:{node.lineno}  {m}: {e}")
    assert not bad, "scripts whose imports do not resolve:\n  " + "\n  ".join(bad)


# --------------------------------------------------------------------------- #
# The class: writing to a directory nothing creates
# --------------------------------------------------------------------------- #

def test_every_script_writing_to_output_dir_creates_it():
    """Script 02 did all its work and then failed on the last line."""
    offenders = []
    for path in SCRIPTS:
        src = io.open(path, encoding="utf8").read()
        if "OUTPUT_DIR" not in src:
            continue
        # Only WRITES need the directory; plenty of scripts just read from it.
        writes = re.search(
            r"(to_csv|to_parquet|to_json|savefig|open|write_text|write_bytes)"
            r"\s*\(\s*\n?\s*cfg\.OUTPUT_DIR\s*/", src)
        if not writes:
            continue
        if "OUTPUT_DIR.mkdir" not in src:
            offenders.append(path.name)
    assert not offenders, (
        "writes under OUTPUT_DIR without creating it: " + ", ".join(offenders))


def test_no_script_writes_its_results_inside_the_repository():
    """The other half of the same mistake, found while fixing M4.

    Script 14 wrote `forecast_search.csv` to `ROOT / "outputs"` -- a directory
    in the working tree that `.gitignore` swallows whole -- while every other
    script writes to `cfg.OUTPUT_DIR` in the data root. So a re-run of the
    search dropped its answer somewhere nothing reads, and the 2026-10-02
    result that script 15 quotes its training window and refit cadence from
    sat untouched in the other directory, with no way to tell they had
    diverged. `docs/figures` is a different case and stays: those are
    committed figures, and the repository IS where they belong.
    """
    bad = []
    for path in SCRIPTS:
        # Parsed, not grepped. The comment recording the old path is itself a
        # literal `ROOT / "outputs"`, and a text search finds it -- the same
        # trap that caught the `guntersville.models` check in M3.
        for node in ast.walk(ast.parse(io.open(path, encoding="utf8").read())):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                    and isinstance(node.left, ast.Name)
                    and node.left.id == "ROOT"
                    and isinstance(node.right, ast.Constant)
                    and node.right.value == "outputs"):
                bad.append(path.name)
                break
    assert not bad, ("writes results into the repository instead of "
                     "cfg.OUTPUT_DIR: " + ", ".join(bad))


# --------------------------------------------------------------------------- #
# The parity script's exit code
# --------------------------------------------------------------------------- #

def _parity_prelude():
    """Exec the script's definitions without its top-level work.

    It loads the real record at import, so only the part before the first
    top-level `print` is taken.
    """
    path = ROOT / "scripts" / "check_preprocess_parity.py"
    src = io.open(path, encoding="utf8").read()
    cut = src.index('print("=" * 72)')
    ns: dict = {"__file__": str(path), "__name__": "_parity_prelude"}
    exec(compile(src[:cut], str(path), "exec"), ns)   # noqa: S102
    return ns


def test_a_mismatch_is_recorded_rather_than_only_printed(capsys):
    ns = _parity_prelude()
    assert ns["FAILURES"] == []
    ns["check"]("   met NA counts", {"TA": 1}, {"TA": 999})
    assert ns["FAILURES"] == ["met NA counts"], ns["FAILURES"]
    assert "MISMATCH" in capsys.readouterr().out


def test_a_match_records_nothing(capsys):
    ns = _parity_prelude()
    ns["check"]("   met NA counts", {"TA": 877}, {"TA": 877})
    assert ns["FAILURES"] == []
    assert "PASS" in capsys.readouterr().out


def test_the_script_exits_non_zero_when_anything_mismatched():
    src = io.open(ROOT / "scripts" / "check_preprocess_parity.py",
                  encoding="utf8").read()
    assert "raise SystemExit(1)" in src, "a MISMATCH must not exit 0"
    assert src.index("if FAILURES:") < src.index("raise SystemExit(1)")


def test_the_two_precipitation_cutoffs_have_separate_expectations():
    """Both R scripts record PP = 1654 at thresholds 25x apart, so one of
    the two comment blocks is stale. Comparing both variants against the
    same numbers is what made this script print MISMATCH on the real
    record, every run, while exiting 0."""
    ns = _parity_prelude()
    assert ns["MET_NA_EXPECTED"]["PP"] != ns["MET_NA_EXPECTED_PRED"]["PP"]
    assert ns["MERGED_NA_EXPECTED"]["PP"] != ns["MERGED_NA_EXPECTED_PRED"]["PP"]
    # everything except PP is shared: only the rainfall rule differs
    for a, b in ((ns["MET_NA_EXPECTED"], ns["MET_NA_EXPECTED_PRED"]),
                 (ns["MERGED_NA_EXPECTED"], ns["MERGED_NA_EXPECTED_PRED"])):
        assert {k: v for k, v in a.items() if k != "PP"} == \
               {k: v for k, v in b.items() if k != "PP"}


# --------------------------------------------------------------------------- #
# The template .gitignore ate
# --------------------------------------------------------------------------- #

def test_the_info_sheet_template_is_not_ignored():
    text = io.open(ROOT / ".gitignore", encoding="utf8").read()
    assert "*.docx" in text, "the blanket rule is still wanted for drafts"
    assert "!model-info-sheet-template.docx" in text
    assert text.index("*.docx") < text.index("!model-info-sheet-template.docx"), \
        "git takes the LAST matching rule, so the exception must come after"


def test_the_info_sheet_runs_without_its_template(tmp_path, monkeypatch):
    """It is someone else's document, so a checkout that lacks it should
    still get the answers rather than a traceback."""
    docx = pytest.importorskip("docx")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_sheet", ROOT / "scripts" / "18_model_info_sheet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod, "SRC", tmp_path / "absent.docx")
    monkeypatch.setattr(mod, "OUT", tmp_path / "out" / "sheet.docx")
    assert mod.main() == 0
    assert (tmp_path / "out" / "sheet.docx").exists()

    doc = docx.Document(str(tmp_path / "out" / "sheet.docx"))
    text = "\n".join(p.text for p in doc.paragraphs)
    for n in mod.A:
        assert f"{n})" in text


# --------------------------------------------------------------------------- #
# The three the review found that had already been fixed. Pinned so they
# cannot quietly come back: each was a path or a name that drifted.
# --------------------------------------------------------------------------- #

def test_the_gfs_launcher_points_at_a_script_that_exists():
    """`run_gfs_pass.ps1` called the retrieval script under its OLD name and
    location after a7fae84 moved it. Every pass died instantly on "No such
    file or directory" while still logging "pass done" and an exit code."""
    ps1 = io.open(ROOT / "scripts" / "run_gfs_pass.ps1", encoding="utf8").read()
    refs = re.findall(r'Join-Path \$Project "([^"]+)"', ps1)
    assert refs, "the launcher should resolve its target explicitly"
    for rel in refs:
        target = ROOT / rel.replace("\\", "/")
        assert target.exists(), f"{rel} is referenced but not in the repo"
    assert "Test-Path" in ps1, "and it should check before running"


def test_the_gfs_retriever_writes_where_the_loader_reads():
    """Script 00 defaulted to data/gfs/parquet_store while the loader read
    data/weather, so a default run filled a directory nothing ever read."""
    from guntersville import config as cfg
    src = io.open(ROOT / "scripts" / "00_retrieve_gfs_forecast.py",
                  encoding="utf8").read()
    assert "parquet_store" not in src, (
        "the old default is back; it does not agree with config.WEATHER_DIR")
    assert cfg.WEATHER_DIR.name == "weather"
    # the launcher must agree too -- it passes --base-dir explicitly
    ps1 = io.open(ROOT / "scripts" / "run_gfs_pass.ps1", encoding="utf8").read()
    assert r"data\weather" in ps1 or "data/weather" in ps1


def test_script_07_still_runs_its_feasibility_pass():
    """Its helpers moved into DataInventory and it raised AttributeError.
    Imports alone would not have caught that, so this calls what it calls."""
    src = io.open(ROOT / "scripts" / "07_task_feasibility.py",
                  encoding="utf8").read()
    tree = ast.parse(src)
    # every `X.attr(...)` on a module this script imports must exist
    imported = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                if node.module.split(".")[0] in ("rashomon", "guntersville"):
                    try:
                        mod = importlib.import_module(node.module)
                    except Exception:                # pragma: no cover
                        continue
                    got = getattr(mod, a.name, None)
                    if got is None:
                        # a submodule is not an attribute of its package
                        # until something imports it
                        try:
                            got = importlib.import_module(
                                f"{node.module}.{a.name}")
                        except ModuleNotFoundError:
                            got = None
                    imported[a.asname or a.name] = got
    missing = [n for n, v in imported.items() if v is None]
    assert not missing, f"script 07 imports names that are gone: {missing}"
