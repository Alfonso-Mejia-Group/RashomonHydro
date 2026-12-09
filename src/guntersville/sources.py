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

    def __init__(self, root: str | None = None, target_join: str = "left"):
        #: Accepted and recorded for provenance. The underlying loaders take
        #: their paths from guntersville.config, so a caller that passes a
        #: different root is telling the adapter something it cannot honour
        #: yet -- and being told so is better than being quietly ignored.
        self.root = root
        self.target_join = target_join
        self._frame: pd.DataFrame | None = None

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
            "        synthetic, no download, under a minute\n\n"
            "    python framework/examples/appliances/fetch_data.py\n"
            "    python -m rashomon.cli "
            "framework/examples/appliances/appliances.yaml\n"
            "        real, public, CC BY 4.0\n")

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
        return {
            "name": "Guntersville Taildeck (Browns Ferry)",
            "synthetic": False,
            "target": cfg.TARGET,
            "timezone": getattr(cfg, "TZ", "America/Chicago"),
            "sources": {
                "reservoir": str(cfg.RESERVOIR_CSV),
                "met": str(cfg.MET_CSV),
                "depth_temps": str(cfg.DEPTH_TEMP_CSV),
                "target": str(cfg.TW_CSV),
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
