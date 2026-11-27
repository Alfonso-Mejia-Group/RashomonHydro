"""Generate a categorical palette that is separable under colour-vision deficiency.

RUN THIS IN A THROWAWAY VENV, not the project environment:

    python -m venv .palette-venv
    .palette-venv/Scripts/python -m pip install colour-science
    .palette-venv/Scripts/python framework/make_palette.py

colour-science requires numpy>=2.0 and this project pins numpy==1.26.4, so the
two cannot share an environment. That is fine, and arguably a feature: palette
generation is a DESIGN-TIME activity. The output is a list of hex values
recorded in source; the framework never imports colour-science at runtime.

What this established -- and what it did NOT
-------------------------------------------
The palette this was written to replace was chosen by eye, and measuring it
showed what that costs: 8 of 12 colours below the chroma floor (reading as
grey), and a worst adjacent pair at delta-E 10.6 for NORMAL vision against a
floor of 15 -- Huber and ElasticNet sit side by side in the results table and
could not be told apart by anyone.

So the old palette had to go. But the generated replacement did NOT win:

    N=12, one lightness      min dE 2.5    hue alone cannot separate under
                                           dichromacy; protan and deutan both
                                           collapse red against green
    N=10, lightness freed    min dE 9.4    clears the CVD floor of 8, then
                                           fails the normal-vision floor (10.9
                                           against 15) and contrast
    reference theme, N=8     passes all five checks

The off-the-shelf eight won on the full criterion. This optimiser maximises the
minimum separation and nothing else, and a palette has five constraints --
lightness band, chroma floor, CVD separation, normal-vision separation,
contrast. Optimising one of five and checking the rest afterwards is how you
produce a confident answer to the wrong question, which is what happened here.

What the exercise was worth is the CEILING it measured: eight is about as far
as a categorical ramp goes while staying separable under full dichromacy. That
number is why the dashboard greys everything past the eighth family rather than
inventing a ninth hue. palette.json is the failed N=10 run, kept as the record
behind that claim -- it is NOT the palette in use. The palette in use is in
dashboard/src/js/00-config.js.

Method
------
Work in OKLCh. Vary lightness within a band and hue freely, holding chroma
fixed, then place the set to maximise the MINIMUM pairwise difference evaluated
simultaneously under normal vision and three colour-vision deficiencies --
because a palette is only as good as its closest pair under the least forgiving
observer. Anyone extending this should put the other four constraints inside
the objective rather than after it.

Severity is set to 1.0 (full dichromacy). That is harsher than most of the
affected population experiences, and deliberately so: a palette tuned to
average severity fails the people it most needs to serve.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

try:
    import colour
    from colour.blindness import matrix_cvd_Machado2009
except ImportError:
    sys.exit(__doc__.split("What this established")[0] +
             "\ncolour-science is not importable here. Read the header.")

# Fixed in OKLCh. Lightness mid-range so every hue clears contrast against a
# light surface without any of them dominating; chroma high enough to clear the
# "reads as grey" floor the old palette failed, low enough to stay in gamut for
# every hue (yellow and green run out of sRGB first).
LIGHTNESS = 0.62
CHROMA = 0.135
N_DEFAULT = 12
CVD = ("Protanomaly", "Deuteranomaly", "Tritanomaly")
SEVERITY = 1.0


def oklch_to_hex(L: float, C: float, h_deg: float) -> str:
    """OKLCh -> sRGB hex, clipped to gamut."""
    h = np.deg2rad(h_deg)
    oklab = np.array([L, C * np.cos(h), C * np.sin(h)])
    xyz = colour.Oklab_to_XYZ(oklab)
    rgb = colour.XYZ_to_sRGB(xyz)
    rgb = np.clip(rgb, 0.0, 1.0)
    return "#" + "".join(f"{int(round(v * 255)):02X}" for v in rgb)


def hex_to_oklab(hx: str) -> np.ndarray:
    rgb = np.array([int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return colour.XYZ_to_Oklab(colour.sRGB_to_XYZ(rgb))


def simulate(hx: str, deficiency: str) -> str:
    """How `hx` appears to a dichromat, via Machado et al. (2009)."""
    rgb = np.array([int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    m = matrix_cvd_Machado2009(deficiency, SEVERITY)
    out = np.clip(m @ rgb, 0.0, 1.0)
    return "#" + "".join(f"{int(round(v * 255)):02X}" for v in out)


def min_separation(hexes: list[str]) -> tuple[float, str]:
    """Worst pairwise OKLab distance across normal vision and each deficiency.

    The minimum over ALL observers, not the average: a palette is judged by its
    closest pair under the least forgiving one.
    """
    worst, where = float("inf"), ""
    for observer in ("normal",) + CVD:
        seen = [hex_to_oklab(h if observer == "normal" else simulate(h, observer))
                for h in hexes]
        for i in range(len(seen)):
            for j in range(i + 1, len(seen)):
                d = float(np.linalg.norm(seen[i] - seen[j]) * 100)
                if d < worst:
                    worst, where = d, f"{hexes[i]}<->{hexes[j]} ({observer})"
    return worst, where


#: Lightness is allowed to vary within this band, and that is the whole trick.
#: Hue alone cannot separate a categorical set under dichromacy -- protan and
#: deutan collapse red against green, so twelve evenly spaced hues at one
#: lightness come out at dE 2.5, against a floor of 8. Lightness survives every
#: deficiency, so it is the channel that does the work. The band is bounded
#: because a set spanning near-black to near-white stops reading as peers.
L_BAND = (0.50, 0.78)


def _hexes(params: list[tuple[float, float]]) -> list[str]:
    return [oklch_to_hex(L, CHROMA, h) for L, h in params]


def optimise(n: int, seed: int = 0, iters: int = 6000) -> list[tuple[float, float]]:
    """(lightness, hue) pairs maximising the minimum separation.

    Local search with annealing, from even hue spacing and lightness spread
    across the band. Even spacing in hue is not even spacing in perception, and
    each deficiency collapses a different part of the wheel, so the optimum is
    nowhere near uniform and has to be searched for.
    """
    rng = np.random.default_rng(seed)
    lo, hi = L_BAND
    params = [(lo + (hi - lo) * (i % 3) / 2.0, 360.0 * i / n) for i in range(n)]
    best = min_separation(_hexes(params))[0]
    hstep, lstep = 30.0, 0.06
    for k in range(iters):
        i = int(rng.integers(n))
        trial = list(params)
        L, h = trial[i]
        trial[i] = (float(np.clip(L + rng.normal(0, lstep), lo, hi)),
                    float((h + rng.normal(0, hstep)) % 360))
        score = min_separation(_hexes(trial))[0]
        if score > best:
            params, best = trial, score
        if k and k % 1200 == 0:
            hstep, lstep = max(3.0, hstep * 0.6), max(0.008, lstep * 0.6)
    return params


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_DEFAULT
    print(f"generating {n} categorical colours at L={LIGHTNESS} C={CHROMA}\n")

    params = optimise(n)
    hexes = _hexes(params)
    order = np.argsort([h for _, h in params])
    hexes = [hexes[i] for i in order]
    params = [params[i] for i in order]
    hues = [round(h, 1) for _, h in params]
    lights = [round(L, 3) for L, _ in params]

    worst, where = min_separation(hexes)
    print(f"{'#':>3}  {'hex':<9}{'L':>6}{'hue':>7}   simulated (protan / deutan / tritan)")
    for i, (hx, L, h) in enumerate(zip(hexes, lights, hues), 1):
        sims = "  ".join(simulate(hx, d) for d in CVD)
        print(f"{i:>3}  {hx:<9}{L:>6}{h:>7}   {sims}")

    print(f"\nminimum separation across all observers: dE {worst:.1f}")
    print(f"  worst pair: {where}")
    print(f"  (dataviz floor: 15 normal-vision, 8 under CVD)")

    out = Path(__file__).with_name("palette.json")
    out.write_text(json.dumps({
        "generated_by": "framework/make_palette.py",
        "space": "OKLCh", "lightness_band": L_BAND, "chroma": CHROMA,
        "lightness": lights,
        "cvd_model": "Machado2009", "cvd_severity": SEVERITY,
        "min_separation_dE": round(worst, 2),
        "colours": hexes, "hues": hues,
    }, indent=1), encoding="utf8")
    print(f"\nwrote {out.name} -- validate it with the dataviz checker before use")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
