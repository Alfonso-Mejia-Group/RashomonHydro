// Run the dashboard's ranking modules headlessly, so the Python side can be
// compared against the JavaScript that actually ships -- not a reimplementation
// of it, which would only prove the reimplementation agrees with itself.
//
// Reads one JSON job on stdin:
//   { data, use, out, axis: {...}, metric: {...} }
// Writes on stdout:
//   { rows: [[candidateIndex, overall, accuracy, maintainability, interpretability], ...] }
//
// Only the modules that carry the algorithm are loaded. They touch the DOM
// solely inside render functions that are never called here, so a bare
// `window` stand-in is enough.

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const JS_DIR = path.join(__dirname, "..", "src", "js");
const NEEDED = ["00-config.js", "10-util.js", "20-ranking.js"];

const sandbox = { window: {}, console, document: undefined };
vm.createContext(sandbox);
for (const name of NEEDED) {
  const file = path.join(JS_DIR, name);
  if (!fs.existsSync(file)) {
    process.stderr.write("missing module: " + file + "\n");
    process.exit(2);
  }
  vm.runInContext(fs.readFileSync(file, "utf8"), sandbox, { filename: name });
}

const B = sandbox.window.Bench;
if (!B || typeof B.scoreAll !== "function") {
  process.stderr.write("modules loaded but Bench.scoreAll is missing\n");
  process.exit(2);
}

let raw = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", d => { raw += d; });
process.stdin.on("end", () => {
  const job = JSON.parse(raw);
  B.DATA = job.data;
  B.state = {
    use: job.use,
    out: job.out,
    axis: job.axis,
    metric: job.metric || {}
  };
  const pool = B.DATA.uses[job.use].candidates;
  const idx = new Map(pool.map((c, i) => [c, i]));
  const r = B.scoreAll();
  process.stdout.write(JSON.stringify({
    rows: r.rows.map(x => [
      idx.get(x.c), x.overall,
      x.axisScores.accuracy, x.axisScores.maintainability, x.axisScores.interpretability
    ])
  }));
});
