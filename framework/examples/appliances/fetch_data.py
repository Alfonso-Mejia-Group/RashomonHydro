"""Fetch the UCI Appliances Energy Prediction dataset.

    python framework/examples/appliances/fetch_data.py

The data is NOT committed. It is 11.4 MB, it is not ours, and a repository
that carries someone else's dataset has to keep carrying it -- through every
clone, every fork and every change of licence upstream. A fetch script makes
the provenance explicit and keeps the dependency at arm's length.

Licence
-------
Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the
dataset page. Attribution is a condition of use, not a courtesy, so it is
recorded here, in the manifest and in the adapter's describe():

    Candanedo, L. (2017). Appliances Energy Prediction [Dataset].
    UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G

    Introductory paper: L. Candanedo, V. Feldheim, D. Deramaix, "Data driven
    prediction models of energy use of appliances in a low-energy house",
    Energy and Buildings, Volume 140, 2017.

The dataset page also records that permission was obtained from Reliable
Prognosis (rp5.ru) for distribution of the weather portion.
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://archive.ics.uci.edu/static/public/374/"
       "appliances+energy+prediction.zip")
MEMBER = "energydata_complete.csv"
_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
from rashomon import paths as _paths  # noqa: E402

# Fetch INTO the data root, so the file lands where the loader looks.
DEST = _paths.data_root(_ROOT) / "data" / "external" / "appliances"

#: Checked rather than trusted. A silently different file upstream would
#: change every number in the example without changing a line of code, and
#: the first sign would be a result that no longer matches the README.
EXPECTED_BYTES = 11_979_363
EXPECTED_ROWS = 19_735


def fetch(force: bool = False) -> Path:
    out = DEST / MEMBER
    if out.exists() and not force:
        print(f"already present: {out}  ({out.stat().st_size:,} b)")
        return out

    DEST.mkdir(parents=True, exist_ok=True)
    print(f"fetching {URL}")
    # A generic client name: the host asks for identification, not for
    # anything about who is running this.
    req = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=180) as r:   # noqa: S310
        blob = r.read()
    print(f"  {len(blob):,} bytes")

    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        if MEMBER not in names:
            raise SystemExit(f"{MEMBER} not in the archive; found {names}")
        data = z.read(MEMBER)
    out.write_bytes(data)

    digest = hashlib.sha256(data).hexdigest()
    print(f"wrote {out}")
    print(f"  {len(data):,} bytes   sha256 {digest[:16]}...")
    if len(data) != EXPECTED_BYTES:
        print(f"  NOTE: expected {EXPECTED_BYTES:,} bytes. The upstream file "
              f"has changed; the example's published numbers were produced "
              f"from the original and may no longer match.")
    return out


def main() -> int:
    force = "--force" in sys.argv
    path = fetch(force=force)
    try:
        import pandas as pd
        n = len(pd.read_csv(path, usecols=["date"]))
        print(f"  {n:,} rows" +
              ("" if n == EXPECTED_ROWS else
               f"   NOTE: expected {EXPECTED_ROWS:,}"))
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
