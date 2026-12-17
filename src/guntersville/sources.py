"""DataSource adapter for the Guntersville Taildeck record.

This closes a gap that had gone unnoticed: `framework/examples/guntersville.yaml`
has been naming `guntersville.sources:TaildeckSource` as its adapter since the
manifest was drafted, and no such module existed. `verify_equivalence.py`
passed throughout, because it resolves metrics and models and never touches the
datasource -- a reminder that a check which passes tells you only about what it
checks.

What the adapter is for
-----------------------
The framework must not know what a reservoir is. Everything domain-specific --
which CSVs, which sentinel values, how depth temperatures are named, that the
target gage may be absent while every predictor is present -- lives here and
nowhere above. The framework receives one tidy frame and a declared set of
candidate feature groups.

This adapter is therefore thin on purpose. It wraps the loading that
`guntersville.data` already does rather than reimplementing it, so the manifest
path and the script path read the same bytes through the same code. An adapter
that parsed the files a second time would be a second definition of the record,
and the two would drift.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from rashomon import paths as _paths
from typing import Any

import pandas as pd

from . import config as cfg
from . import data as gdata
from . import features as feat


class TaildeckSource:
    """Hourly water temperature at the Browns Ferry Taildeck station.

    Satisfies the DataSource protocol in src/rashomon/protocols.py.
    """

    def __init__(self, root: str | None = None, target_join: str = "left",
                 synthetic: bool | None = None):
        #: SAID, rather than quietly ignored. The comment here used to claim
        #: `root` was "accepted and recorded for provenance", and that a
        #: caller passing one it could not honour would be told so -- and
        #: then the value was stored and nothing else. It was not recorded
        #: either: `describe()` never mentioned it. Meanwhile the shipped
        #: manifest passed `root: data/`, which pointed nowhere and did
        #: nothing, for the life of the file (review finding M7).
        #:
        #: There is no per-instance root to honour. Every path comes from
        #: `guntersville.config`, which reads RASHOMON_DATA_ROOT once at
        #: import. A root that silently does nothing is how an analysis ends
        #: up reading a record nobody chose, so an unhonourable one is now
        #: fatal rather than ornamental.
        self.root = str(root) if root is not None else None
        if root is not None:
            want, have = Path(root), Path(cfg.DATA_ROOT)
            if want.resolve() != have.resolve():
                raise SystemExit(
                    f"TaildeckSource was given root={root!r} and cannot "
                    f"honour it.\n\n"
                    f"  Every path this adapter reads comes from "
                    f"guntersville.config, which\n"
                    f"  takes the data root from the environment, once:\n\n"
                    f"      RASHOMON_DATA_ROOT -> {have}\n"
                    f"      requested          -> {want.resolve()}\n\n"
                    f"  Set the variable instead, or drop the parameter. "
                    f"This used to be\n  accepted and ignored.\n")
        self.target_join = target_join
        #: A DECLARATION about the record behind the configured paths, not a
        #: measurement of it. It was hard-coded `False`, which is a claim
        #: this adapter has no way to check: a plausible stand-in written to
        #: the same filenames loads identically and would have been reported
        #: as the real gage record. `None` means nobody said, and
        #: `describe()` publishes a fingerprint either way so that whatever
        #: was read can be identified afterwards. See `_fingerprint`.
        self.synthetic = None if synthetic is None else bool(synthetic)
        self._frame: pd.DataFrame | None = None
        self._fframe: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        """The merged record, un-split and un-transformed.

        `target_join="left"` keeps hours where every PREDICTOR is present and
        the target gage is not. Those rows cannot be scored and can be
        predicted, and dropping them would delete 566 hours of 2024 that the
        model handles perfectly well. The framework is built to expect this;
        the manifest's exclusions do the same thing for the gage outage.
        """
        # Cached. `feature_groups` needs the column list, and parsing four
        # CSVs twice to answer a question about names is a waste the caller
        # has no way to see or avoid.
        if self._frame is None:
            self._require_data()
            frame = gdata.preprocess_extended(target_join=self.target_join)
            if "date" not in frame.columns:
                raise RuntimeError(
                    "preprocess_extended returned no 'date' column; the "
                    "protocol requires a timestamp column.")
            self._frame = frame
        return self._frame

    @staticmethod
    def _require_data() -> None:
        """Fail with an explanation rather than a FileNotFoundError.

        A clone of this repository does NOT contain the reservoir record.
        The data is public; it is simply not committed, because it is large
        and a git repository is a poor distribution channel for someone
        else's record. There is no fetch script yet, which is a gap rather
        than a policy -- the appliances example has one and this could.

        Without this check the first thing a new reader sees is a traceback
        ending in a CSV filename they have never heard of, which reads as a
        broken repository rather than as a licensing boundary. The two
        examples that DO run are named, because "you cannot run this one" is
        only useful beside "run these instead".
        """
        missing = [q for q in (cfg.RESERVOIR_CSV, cfg.MET_CSV,
                               cfg.DEPTH_TEMP_CSV, cfg.TW_CSV)
                   if not Path(q).exists()]
        if not missing:
            return
        names = "\n       ".join(Path(q).name for q in missing)
        raise SystemExit(
            "The Guntersville reservoir record is not present, and is "
            "not shipped with this repository.\n\n"
            f"  missing from {Path(cfg.RESERVOIR_CSV).parent}:\n"
            f"       {names}\n\n"
            f"{_paths.explain(cfg.PROJECT_ROOT)}\n\n"
            "  These are TVA / Browns Ferry gage series. The data is "
            "public; it is\n  simply not committed here, because it is "
            "large and a git repository\n  is a poor distribution channel "
            "for someone else's record. There is\n  no fetch script yet, "
            "which is a gap rather than a policy.\n\n"
            "  Two worked examples run without them:\n\n"
            "    python -m rashomon.cli "
            "framework/examples/building/building.yaml\n"
            "        synthetic, no download, about two hours\n\n"
            "    python framework/examples/appliances/fetch_data.py\n"
            "    python -m rashomon.cli "
            "framework/examples/appliances/appliances.yaml\n"
            "        real, public, CC BY 4.0\n")

    def forecast_frame(self) -> pd.DataFrame:
        """One row per ``(analysis_time, lead_hour)``: the forecast's frame.

        THE MANIFEST HAS ASKED FOR THIS SINCE IT WAS WRITTEN and never got
        it. `framework/examples/guntersville.yaml` declares
        `forecast.inputs.source: adapter`, which tells the runner to call
        exactly this method; there was no such method, so the runner printed
        a line and returned nothing, and the whole forecast half of the
        shipped reservoir manifest was dead for the life of the file
        (review finding M7). Nothing failed, because nothing checked: the
        forecast block parsed, validated and ran zero candidates.

        The method the runner looks for was not in the DataSource protocol
        either, so there was no contract for an adapter author to satisfy.
        It is now -- see `rashomon.protocols.DataSource`.

        WHAT MAKES THIS A FORECAST FRAME rather than the record reindexed.
        `TA`/`TD`/`RW` are the GFS *forecast* at that lead, carrying the
        forecast's own error, which grows with lead; `TW` is the gage, and
        `anchor_obs` is the gage reading at the ORIGIN -- known at issue
        time by definition. Training on this is bias-correcting real
        forecast inputs. Substituting observations would measure a
        different and much easier problem, which is why `inputs.source`
        exists as a manifest decision at all.

        The frame is built once and cached: the runner asks for it once per
        call, but `load()` is cached for the same reason and a reader
        comparing the two should not find one of them re-reading 5,828
        parquet files per architecture.

        Carried in the manifest's own timezone rather than UTC (the
        underlying default), so the two frames this adapter returns are on
        one clock. The runner compares origins against manifest windows,
        which are tz-aware in that zone; comparing across zones would be
        arithmetically correct and unreadable in a traceback.
        """
        if self._fframe is None:
            self._require_data()
            self._require_forecast_archive()
            from . import gfs as ggfs       # pyarrow; not every caller wants it
            frame = ggfs.lead_resolved_frame(tz=getattr(cfg, "TZ", "UTC"))
            need = ("analysis_time", "lead_hour", "valid_time", "anchor_obs",
                    cfg.TARGET)
            missing = [c for c in need if c not in frame.columns]
            if missing:
                raise RuntimeError(
                    f"lead_resolved_frame() returned no {missing} column(s); "
                    f"the forecast protocol requires {list(need)}.")
            self._fframe = frame
        return self._fframe

    @staticmethod
    def _require_forecast_archive() -> None:
        """Fail with an explanation rather than a FileNotFoundError.

        The same courtesy `_require_data` extends to the gage record. The
        GFS archive is a separate download and a separate several hundred
        megabytes, so a clone with the reservoir CSVs can still be missing
        it, and the failure then surfaces from inside a pyarrow dataset scan
        naming a directory the reader has never heard of.
        """
        from . import gfs as ggfs
        missing = [v for v in ggfs.GFS_VARIABLES
                   if not ggfs.variable_dir(v).exists()]
        if not missing:
            return
        raise SystemExit(
            "The GFS forecast archive is not present, and is not shipped "
            "with this repository.\n\n"
            f"  expected under {Path(cfg.WEATHER_DIR) / 'gfs' / cfg.SITE_ID}:\n"
            f"       {', '.join(missing)}\n\n"
            f"{_paths.explain(cfg.PROJECT_ROOT)}\n\n"
            "  It is public NOAA data. Retrieve it with:\n\n"
            "    python scripts/00_retrieve_gfs_forecast.py\n\n"
            "  Without it this manifest's SIMULATION half still runs; only "
            "the\n  forecast half needs forecast meteorology.\n")

    def _fingerprint(self) -> dict[str, dict]:
        """What was actually read, in a form someone else can check.

        `describe()`'s job, in the protocol's own words, is that "a result
        whose data cannot be identified is not reproducible". It listed four
        PATHS, which identify where a file was, not what was in it -- and
        said `synthetic: False` about contents it never looked at. A stand-in
        written to those paths produced a bench that claimed the TVA record.

        A digest cannot prove a record is genuine; nothing here can. It can
        make two runs comparable and make a substitution visible after the
        fact, which is the difference between a claim and a checkable claim.
        Four files, 27 MB, 0.03 s -- cheap enough not to need a flag.
        """
        out: dict[str, dict] = {}
        for name, path in (("reservoir", cfg.RESERVOIR_CSV),
                           ("met", cfg.MET_CSV),
                           ("depth_temps", cfg.DEPTH_TEMP_CSV),
                           ("target", cfg.TW_CSV)):
            p = Path(path)
            if not p.exists():
                out[name] = {"present": False}
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            out[name] = {"present": True, "bytes": p.stat().st_size,
                         "sha256": h.hexdigest()}
        return out

    def feature_groups(self) -> dict[str, list[str]]:
        """The seven declared feature sets, plus the manual selection.

        Resolved from the same category map `features.build_feature_sets` uses,
        so the sets the manifest path sees are the sets the paper's Table 1
        describes. Defined a priori: they are part of the hypothesis space, and
        choosing them after looking at the data would be selection the
        framework cannot detect on your behalf.
        """
        frame = self.load()
        groups = {
            "reservoir": cfg.RESERVOIR_COLS,
            "met": cfg.MET_COLS,
            "depth": cfg.DEPTH_TEMP_COLS,
        }
        out: dict[str, list[str]] = {}
        for name, categories in feat.FEATURE_SET_CATEGORIES.items():
            cols: list[str] = []
            for category in categories:
                cols += [c for c in groups[category] if c in frame.columns]
            if cols:
                out[name] = cols

        manual = [c for c in out.get("final_temp_res_met", [])
                  if c not in set(getattr(cfg, "MANUAL_SELECTION_DROP", []))]
        if manual:
            out["manual_selection"] = manual
        return out

    def describe(self) -> dict[str, Any]:
        """Provenance for the export, with nothing in it this adapter cannot
        support.

        `synthetic` was the literal `False`. That is a statement about the
        CONTENTS of four configured paths, and this adapter never looks: a
        plausible stand-in written to the same filenames loads identically,
        and every run on it would have been published as the TVA gage
        record. It is now whatever the caller declared -- `None` when nobody
        did -- and `fingerprint` carries the evidence that makes the
        declaration checkable. Review finding M7.
        """
        return {
            "name": "Guntersville Taildeck (Browns Ferry)",
            "synthetic": self.synthetic,
            # No `data_root` beside this, and no absolute path inside
            # `sources` below either. This dict is published --
            # `export.build_payload` puts it in bench.json whole -- and one
            # copy of somebody's home directory in a shared artefact is one
            # more than the provenance needs. The fingerprint is what
            # identifies the record, and it names no machine.
            #
            # The comment used to stop at refusing a SECOND copy while four
            # first copies sat in `sources`, which is the shape of defect
            # this review keeps finding: a stated principle applied to the
            # change in front of it and not to the code beside it.
            "fingerprint": self._fingerprint(),
            "target": cfg.TARGET,
            "timezone": getattr(cfg, "TZ", "America/Chicago"),
            "sources": {
                "reservoir": _paths.portable(cfg.RESERVOIR_CSV, cfg.DATA_ROOT),
                "met": _paths.portable(cfg.MET_CSV, cfg.DATA_ROOT),
                "depth_temps": _paths.portable(cfg.DEPTH_TEMP_CSV,
                                               cfg.DATA_ROOT),
                "target": _paths.portable(cfg.TW_CSV, cfg.DATA_ROOT),
            },
            # Public data. This said "redistribution UNRESOLVED" while the
            # question was genuinely open, which was the right thing to
            # record then and the wrong thing to leave standing once it was
            # answered. A stale caveat is its own kind of inaccuracy: it
            # tells a reader to be careful about something nobody is still
            # worried about, and it devalues the caveats that are real.
            "licence": "public data (TVA / Browns Ferry gage record)",
            "target_join": self.target_join,
        }
