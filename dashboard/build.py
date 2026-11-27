"""Assemble the Model Selection Bench from its source files.

The dashboard used to be a single 540 KB file with the whole candidate
ensemble pasted into a <script type="application/json"> tag.  That made it
undiffable -- a one-character CSS change showed up as a half-megabyte edit --
and it let the page's copy of the data drift out of step with
``outputs/dashboard_data.json``, which is exactly what happened: the page
carried the post-StandardScaler scores while the exported JSON still held the
pre-fix ones.

So the source is now split, and this script puts it back together:

  src/index.html      markup, with build: markers for the parts that change
  src/css/bench.css   styles
  src/js/*.js         modules, loaded in filename order
  data/bench.json     the candidate ensemble

Two outputs, from the same parts:

  dist/index.html             standalone page, everything inlined, opens
                              from disk with no server
  dist/index.artifact.html    the same page as a fragment (no doctype, html,
                              head or body) for publishing as an Artifact,
                              whose host supplies that skeleton

Dev loop is ``python dashboard/build.py --serve``, which serves the source
directory so the page can fetch the data, and rebuilds nothing.
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
DATA = HERE / "data" / "bench.json"
DIST = HERE / "dist"


def _region(html: str, name: str, replacement: str) -> str:
    """Swap the contents of a <!-- build:name --> ... <!-- /build:name --> block."""
    pattern = re.compile(
        r"<!--\s*build:%s\s*-->.*?<!--\s*/build:%s\s*-->" % (name, name),
        re.S,
    )
    if not pattern.search(html):
        raise SystemExit("build: no <!-- build:%s --> region in src/index.html" % name)
    return pattern.sub(lambda _: replacement, html, count=1)


def _js_sources() -> list[Path]:
    files = sorted((SRC / "js").glob("*.js"))
    if not files:
        raise SystemExit("build: no modules in src/js")
    return files


def _inline_fonts(css: str) -> str:
    """Rewrite url("fonts/x.woff2") into a base64 data URI.

    The stylesheet keeps RELATIVE font urls so the dev server at
    src/index.html loads them straight from disk. dist/index.html has no disk
    beside it -- it is one file, handed to someone else -- so the bytes have
    to travel inside it.

    A missing face is fatal rather than skipped. The failure that prevents is
    the quiet one: a page that renders, looks almost right, and reflows
    because a weight fell back to system-ui with nothing said.
    """
    import base64
    import re

    def sub(m):
        rel = m.group(1)
        f = SRC / rel
        if not f.exists():
            raise SystemExit(
                "build: %s is referenced by bench.css but is missing.\n"
                "       Fonts live in dashboard/src/fonts/ and are checked in;\n"
                "       restore it rather than dropping the @font-face rule." % f)
        b64 = base64.b64encode(f.read_bytes()).decode("ascii")
        return 'url("data:font/woff2;base64,%s") format("woff2")' % b64

    pattern = r'url\("(fonts/[^"]+\.woff2)"\) format\("woff2"\)'
    out, n = re.subn(pattern, sub, css)
    if n == 0:
        raise SystemExit(
            "build: no @font-face url()s matched in bench.css.\n"
            "       dist/index.html would carry no fonts and fall back to\n"
            "       system-ui, reflowing the layout. Check the url() form.")
    print("   embedded %d font faces" % n)
    return out


def build(fragment: bool = False, data: Path | None = None,
          out: Path | None = None) -> Path:
    """Build the page.

    `data` and `out` default to this project's own bench, which is what
    the reservoir pipeline has always produced. Passing them is how a
    different manifest gets its own dashboard: the page is driven entirely
    by the payload, so there is nothing project-specific to vary besides
    which file it reads and where the result lands.
    """
    data = Path(data) if data else DATA
    dist = Path(out).parent if out else DIST
    nl = chr(10)
    html = (SRC / "index.html").read_text(encoding="utf8")
    css = _inline_fonts((SRC / "css" / "bench.css").read_text(encoding="utf8"))

    # Validate rather than trust: a truncated write here would ship a page that
    # renders an empty bench with no error.
    raw = data.read_text(encoding="utf8")
    blob = json.loads(raw)
    n = sum(len(u.get("candidates", [])) for u in blob.get("uses", {}).values())
    if n == 0:
        raise SystemExit("build: %s parsed but holds no candidates" % data)

    bundle = "\n\n".join(
        "/* ==== %s ==== */\n%s" % (p.name, p.read_text(encoding="utf8").rstrip())
        for p in _js_sources()
    )

    html = _region(html, "css", "<style>\n%s\n</style>" % css.rstrip())
    html = _region(html, "js", "<script>\n%s\n</script>" % bundle)
    # The prediction traces are optional: the page renders without them, it
    # just has no timeseries panel. A missing series.json is a note, not a
    # build failure.
    # Companion files belong to the PAYLOAD, not to the directory. These
    # were hardcoded to this project's own series.json, so a page built from
    # another manifest inlined the reservoir's prediction traces alongside
    # that manifest's candidates -- two projects' numbers on one chart, with
    # nothing on the page to say so. A payload named X.json takes X.series
    # .json and X.forecast.json; only the default bench keeps the old names.
    _default = data.name == "bench.json"
    _stem = data.with_suffix("")
    series_path = (data.parent / "series.json" if _default
                   else Path(str(_stem) + ".series.json"))
    if series_path.exists():
        series = json.loads(series_path.read_text(encoding="utf8"))
        n_traces = sum(len(v) for v in series.get("series", {}).values())
    else:
        series, n_traces = None, 0
        print("  note: no data/series.json -- no timeseries panel")

    boot = ('<script id="bench-data" type="application/json">%s</script>' + nl
            ) % json.dumps(blob, separators=(",", ":"), ensure_ascii=False)
    if series is not None:
        boot += ('<script id="series-data" type="application/json">%s</script>' + nl
                 ) % json.dumps(series, separators=(",", ":"), ensure_ascii=False)
    # Forecast traces are optional in the same way the simulation ones are.
    fc_path = (data.parent / "forecast_series.json" if _default
               else Path(str(_stem) + ".forecast.json"))
    if fc_path.exists():
        fc = json.loads(fc_path.read_text(encoding="utf8"))
        boot += ('<script id="fcseries-data" type="application/json">%s</script>' + nl
                 ) % json.dumps(fc, separators=(",", ":"), ensure_ascii=False)
    boot += ("<script>window.Bench.boot("
             'JSON.parse(document.getElementById("bench-data").textContent), '
             'document.getElementById("series-data") '
             '? JSON.parse(document.getElementById("series-data").textContent) '
             ": null, "
             'document.getElementById("fcseries-data") '
             '? JSON.parse(document.getElementById("fcseries-data").textContent) '
             ": null);</script>")
    html = _region(html, "boot", boot)

    if fragment:
        # Artifact hosts supply the doctype/html/head/body skeleton, so hand
        # back the title, the font links, the inlined <style> and the body --
        # and nothing else. Dropping the <style> here is an easy mistake and a
        # silent one: the page still renders, just unstyled. Hence the check.
        body = re.search(r"<body>(.*)</body>", html, re.S)
        style = re.search(r"<style>.*?</style>", html, re.S)
        head_bits = re.findall(r"^<title>.*?</title>|^<link [^>]*>", html, re.M)
        if style is None:
            raise SystemExit("build: no <style> block to carry into the fragment")
        nl = chr(10)
        html = (nl.join(head_bits) + nl + style.group(0) + nl
                + (body.group(1).strip() if body else html))

    # An explicit --out names the file; otherwise the page lands in dist/
    # under its conventional name. The fragment form always sits beside the
    # page it is a fragment of.
    if out:
        target = Path(out)
        if fragment:
            target = target.with_suffix(".artifact.html")
    else:
        target = dist / ("index.artifact.html" if fragment else "index.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf8")
    try:
        shown = target.relative_to(HERE.parent).as_posix()
    except ValueError:          # written outside the repository
        shown = str(target)
    print("%-44s %9s b   (%d candidates, %d traces, %d modules)"
          % (shown, format(target.stat().st_size, ","),
             n, n_traces, len(_js_sources())))
    return target


def serve(port: int = 8765) -> None:
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE), **kw)

        def log_message(self, *a):  # keep the console readable
            pass

    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        url = "http://127.0.0.1:%d/src/index.html" % port
        print("serving %s\n  %s\nCtrl-C to stop." % (HERE, url))
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serve", action="store_true",
                    help="serve the source tree for development instead of building")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--artifact", action="store_true",
                    help="also emit the fragment form for publishing")
    ap.add_argument("--data", default=None, metavar="PATH",
                    help="bench payload to build from (default: this "
                         "project's dashboard/data/bench.json)")
    ap.add_argument("--out", default=None, metavar="PATH",
                    help="where to write the page (default: dashboard/dist/index.html)")
    args = ap.parse_args()

    if args.serve:
        serve(args.port)
        return 0

    build(fragment=False, data=args.data, out=args.out)
    if args.artifact:
        build(fragment=True, data=args.data, out=args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
