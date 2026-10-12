# Ingesting a source

Authoritative ingest protocol — read this whole file once, as the orchestrator, before ingesting.
The page/naming/merge rules live in `schema/CLAUDE.md` and apply throughout.

**Refresh the installed skill before you start.** Run `wikillm install-skill --agent <your agent>`
(or `--path DIR` for any other harness); it overwrites by default, so running it every time is
safe. If it prints `(replaced an older copy)`, the skill text already in your context predates this
engine — restart your session before ingesting. An installed skill carries no version to compare
against, so that one line is the only signal that it is stale. This instruction lives here rather
than only in the skill because a stale skill is exactly the copy that would be missing it.

**Per-part agents get `schema/ingest-part.md`, never this file.** `wikillm next` already emits it
verbatim with the part path and budgets filled in, so you rarely paste it by hand. Sending N agents
this protocol instead costs N× its tokens for guidance they will not use.

The hard constraint: **never load a whole large source into one context, and never load the whole
wiki.** Both blow out and both cause skimming. The shared memory that lets pages merge correctly is
the wiki's own search index — you *search* it, you don't read it into context.

## The short version

Three commands and a loop. Sizing, chunking, unit grouping and dependency order are all
deterministic and all done by the engine — none of it needs a model, and hand-planning it is what
makes an ingest stall before the first page is written.

`$ROOT` below is the wiki path **the user gave you, verbatim** — never a name you chose, never
tidied, never suffixed. If they did not give one, ask; do not guess.

```bash
ROOT="<the path the user gave you>"

# a markdown or text document: it needs NO conversion -- stage it, then split
cp notes.md $ROOT/raw/sources/
wikillm split $ROOT raw/sources/notes.md

# a PDF, and ONLY a PDF: convert first, then split the markdown it produced
wikillm import-pdf $ROOT book.pdf
wikillm split $ROOT raw/sources/book.md

# or a code repo: one manifest per unit, dependencies first
wikillm plan-code $ROOT ../some-repo

# Cap your harness's max-output-tokens at what the budget implies. Larger is NOT a safety
# margin: a server computes `input ceiling = model window - max output`, so an over-large
# reservation 400s the worker on a prompt that would otherwise have fit.
MAXOUT=$(wikillm budget --window 32000 --key output_tokens)

# The CONTEXT number depends on WHO you are telling, and this is the mistake that has cost
# the most. --window is never it: that is the budget dial for one part, and telling a harness
# 32000 makes it compact mid-part.
#
#   A SERVER is told its own window        -> max_model_len, the whole thing.
#   A CLIENT is told when to COMPACT       -> max_model_len MINUS your max-output-tokens,
#                                             because the server only ever sells you that much
#                                             INPUT. Give a client the whole window and it
#                                             watches for a limit the server will never let it
#                                             reach: compaction never fires and the worker runs
#                                             to the wall. Measured three times, each over by
#                                             exactly one token.
#
CEILING=$((131072 - MAXOUT))   # <- your server's max_model_len, minus MAXOUT. Ask it:
#                                   curl -s $ANTHROPIC_BASE_URL/v1/models  (max_model_len)
#   llama.cpp / llama-server   -n $MAXOUT              -c = the SERVER's window
#   ollama                     num_predict $MAXOUT     num_ctx = the SERVER's window
#   OpenAI-compatible          --max-tokens $MAXOUT    context = the SERVER's max_model_len
#   Claude Code (a CLIENT)     CLAUDE_CODE_MAX_OUTPUT_TOKENS=$MAXOUT
#                              CLAUDE_CODE_MAX_CONTEXT_TOKENS=$CEILING
#
# `wikillm loop` derives both from the server and exports them for you; this block is for
# hand-driven runs. `wikillm next` REFUSES to hand out a part if the context is declared and
# the output cap is not, because that combination is never right against a local server.

# then drain the queue — `next` prints the step; exit 1 = clean, exit 5 = DEGRADED
# <your agent> = the command that runs your model on one prompt, and that can WRITE unattended,
# e.g. `claude -p --dangerously-skip-permissions` or `ollama run` — a fresh process inherits no
# permission mode from the session that launched it, and a worker that cannot write claims its
# part, produces nothing, and leaves the queue looking busy
export WIKILLM_LOOP=1   # "a loop is driving" — without it `next` answers with START THE LOOP
while :; do
  step=$(wikillm next $ROOT); rc=$?
  [ $rc -eq 5 ] && { echo "DEGRADED: knowledge is missing — run wikillm lint $ROOT" >&2; break; }
  [ $rc -ne 0 ] && break
  <your agent> -p "$step"
done
wikillm lint $ROOT --fix
```

**Check it before every run:** `wikillm version` reports whether the context window is declared
and whether it matches what the server actually serves. Unset means the worker cannot know when
to compact and will run to the server's ceiling and fail with a hard 400 -- measured twice, both
times over by exactly one token, which is the signature of a process with no brakes rather than
a budget narrowly exceeded. A WRONG value is worse than none: compaction then sizes against a
window that does not exist.


`lint --fix` is the finish line, not `--strict`. It repairs what is mechanically repairable and
exits non-zero on any remaining **error** or on incomplete coverage — a gate a healthy wiki
passes. `--strict` fails on any issue at all, and seven of the eight warning kinds are judgement
calls with no mechanical fix (a duplicate basename is a *merge* decision, an orphan is a *link*
decision), so it is a review flag to read, never a gate to pass.

`wikillm next` walks the phases below in order — split → ingest each part → fix lint errors →
synthesize → fidelity-review → done. Every phase reads its state from the wiki itself (lint's
coverage scan, whether `syntheses/` has pages, a `reviewed:` stamp in frontmatter), so the ingest
resumes correctly after any interruption and there is no progress file to drift.

**Then check the WIKI is not older than the engine.** A wiki carries a COPY of its doctrine taken
when it was created, so an upgraded engine leaves the old protocol in place and you end up
following rules the engine no longer honours:

```bash
wikillm version <root>     # engine, graph bundle, installed skill, and this wiki
wikillm upgrade <root>     # only if it says OUT OF DATE
```

`upgrade` zips the whole wiki into `.wikillm/backups/` first, then refreshes `schema/` (keeping
each replaced file as `<name>.bak`) and runs any pending migrations. It is safe to run when
already current -- it says so and does nothing. **Run it before any workers start, never during a
run:** it rewrites doctrine and takes seconds, which to a pool looks exactly like a hung worker.

## Where a raw source lives

`raw/` is a queue, and a unit moves through it:

- `raw/sources/` — still to do. **Looking at this folder answers "what is left?"**
- `raw/ingested/` — its knowledge pages exist. `wikillm lint --fix` moves it here, and
  moves it back if those pages are later deleted.
- `raw/originals/` — superseded: the monolith `split` cut into parts, or a PDF already
  converted. Never counted as work. (Older wikis call this `assets/`; both are ignored.)

Nothing is ever deleted, and `wikillm status` counts `ingested/` exactly like `sources/` — the totals do not move when a unit is archived. The directory is a LOCATION, not a state:
done-ness is still derived from the link graph, so the folder can never disagree with
coverage. Do not move these files by hand; `lint --fix` puts every one where it belongs.

## Budgets: one window, six numbers

Everything is derived from **one** number — the working context window, in tokens — by
`wikillm.budget.budgets(window)`. Pass `--window` to `split`, `plan-code`, `next`, `budget`, `measure` and
`serve`; the default is 32,000.

| At `--window 32000` | |
|---|---|
| part | 26,000 chars of prose per raw part |
| code | 19,000 **bytes of listed source** per unit |
| read | 32,000 chars of existing pages one part may read back before it must stop |
| merge ceiling | 6,000 chars — above this, `wiki_search include_body` returns `body_omitted` |
| output_tokens | 10,000 **tokens** — set the worker harness's max-output-tokens to this |
| expected_input_tokens | 101,000 **tokens** — what a whole part is predicted to cost, floor included |

Two things that arithmetic accounts for and eyeballing does not. **A window is not all yours**: the
agent's system prompt and tool schemas are resident before the part is read. And **a merge pays for
each page twice** — once read, once rewritten whole, because `merge_shrink` rejects a body that
shrinks. That is why `read` is a *character* budget and not a page count: a count cannot tell eight
800-char pages from eight 12,000-char ones, and only the second blows the window.

**`--window` sizes the source slice. It does NOT cap a worker's context, and nothing here does.**
`read` is advisory — this protocol tells a worker to stop there, nothing makes it — and RESERVE
prices the system prompt and tool schemas but not tool *results*, which accumulate as the worker
reads. `part` + `read` is ~14,500 tokens, yet `expected_input_tokens` puts a real part at ~101,000,
and two have been measured at 99,073 and 121,073. Treat the table as a dial, never as a guarantee.

**So measure it.** After each part, record what the worker actually used — your harness knows the
number even though the engine cannot (`usage.input_tokens`, `prompt_eval_count`,
`tokens_evaluated`; every runtime spells it differently):

```bash
wikillm measure <root> "$part" --input-tokens "$peak"   # once per part, from your harness
wikillm measure <root>                                  # the report, and the window that fits
```

The report inverts the observed ratio into the `--window` that would have held the worst part.
This is calibration data, not a quality gate — fidelity review is the gate, and `no_output` plus
`abandoned` already report workers that ran and wrote nothing. What `measure` adds is the one
number none of those carry: how much context a part really took.

**Max-output-tokens is subtracted from the model window, not added to it.** Every inference server
computes `input ceiling = model window - max output`, whatever it calls the two knobs, so a large
output reservation *shrinks* the room for the part. Reserving 32,000 output on a 131,072-token
server does not cap a worker at 32k — it caps the *input* at 99,072, and the worker dies on a
prompt of 99,073 complaining about a limit of 131,072, which reads like the opposite of the cause.
That is why `output_tokens` is derived by `wikillm budget`: it is otherwise a hand-tuned constant
living outside this repo, in whatever shell launches the workers, and it will not move when
`--window` does.

Code gets less than prose because it tokenizes worse (~3 chars/token vs ~4), a file reader prefixes
every line with its number (~15% on top of the byte count), and a code unit authors more and larger
pages per byte than a chapter does.

**Fewer, fuller parts beat many small ones** — every part costs its own `sources/` page, its own
searches, its own fidelity review, and one more re-merge of every concept that spans the source. So
do not shrink the window below what the model can actually hold. **But do not inflate it either:
below ~70B, skimming is the dominant failure and an over-large part is worse than an extra one.**
The earlier advice to never reduce this for a small model was written when over-splitting was the
only cost worth pricing; for a small model it is backwards. Match `--window` to the model.

## Documents

`wikillm split` cuts on markdown headings and then cuts any section still over the part budget on
paragraph boundaries. A source with no headings at all takes the same size-based path, so a PDF
whose converter produced no heading structure still yields parts. A source already under budget is
left whole, correctly — there is nothing to split.

Import, then `wikillm split` explicitly — `split` tells you when there was nothing to split
rather than printing the input path back as though it were an output.

Pass `--levels N` to force a heading depth when the automatic choice groups too coarsely. You
rarely need it now that oversized sections are cut by size regardless.

**Parts never overlap.** Overlap protects a chunk read *in isolation* — a RAG problem you don't
have: every part is read by an agent writing into one shared, searchable graph, so knowledge near a
boundary is found by searching the page the neighbouring part wrote. Duplicating it instead makes
part N re-author what part N-1 distilled, which is the re-compression that erodes detail. Carry
*context* forward, never content: the page paths each part returns, plus search-before-write.

## Code repos

There is no `raw/` document to stage — `wikillm plan-code <root> <repo>` builds the parts as
**manifests**: one small file per unit listing what to read, never the code itself. It:

**Give it 10 minutes, not your harness's default.** On a large repo `plan-code` walks every
tracked file and stats it; most agent harnesses cap a shell call at **2 minutes**, and the kill
looks exactly like a hang or a crash — no manifests, no error. If your tool takes a timeout, pass
**600000 ms / 600 s**. It writes nothing until the whole plan succeeds, so a killed run leaves no
half-written manifest directory to clean up — but it also leaves you with nothing.


1. **Inventories** via `git ls-files` (rglob when not a git checkout), keeping an allowlist of
   source extensions and dropping generated and vendored trees. Add your own with `--exclude GLOB`.
2. **Packs** files into units under the code budget, one directory at a time in sorted path order.
   A directory that fits stays whole (one unit ≈ one module, which is what makes a coherent page);
   one that doesn't is cut by file; tiny siblings accumulate into full units. **Every file lands in
   exactly one unit** — overlapping units mean two agents author the same class and the second
   silently overwrites the first.
3. **Orders** them dependencies-first from a regex import scan plus a topological sort, falling
   back to leaves-first. Not cosmetic: serial ingest only compounds when a unit's dependencies
   already have pages to merge into.
4. **Writes** `raw/sources/<repo>/NN-<unit>.md`, where `NN` is that order.

Unit count is whatever the budget yields — a large repo legitimately produces many, and that is not
a sign the granularity is wrong. Check the summary line it prints (`N units … largest X of Y
budget`) before starting the loop.

Granularity is a **permanent lint commitment**: an unclaimed manifest warns forever, so `plan-code`
refuses to overwrite an existing manifest directory. Delete them deliberately to re-plan.

Each manifest is then ingested exactly like a document part: the agent reads the manifest, then the
files it lists, then authors `sources/<repo>-NN-<unit>.md` pinned with `source_file:`, plus
`concepts/` (patterns, invariants), `entities/` (modules, classes, services) and `methods/`
(procedures the code implements).

## Why one part per context

*Context stays bounded* — each agent's context is just the part protocol, its one part, and the few
pages its searches surface. It resets between parts, so a 900-page book costs the same per-agent
context as a 3-page paper. The loop gets this for free: each iteration is a fresh process.

One part per *context* is not the same as one part at a *time*. See below.

## Concurrency: what compare-and-swap does and does not cover

**A concurrent merge is refused, not silently applied.** Every read returns a `version` (a hash of
the body); every write carries it back as `base_version`. If the page changed in between, the write
is rejected and the current body handed back to re-fold onto. Nothing is written, so nothing is
lost. This is what makes any parallelism safe at all.

It was not always so. Before this, two agents that read the same page and both wrote `merged: true`
both succeeded and the second silently destroyed the first's contribution — the body *grew*, so the
shrink guard saw nothing wrong, and the wiki's lock is in-process only, giving two separate agent
processes no mutual exclusion. Serialising the whole ingest was the only thing preventing it.

**Safe to parallelize: the fidelity review.** One agent per source. Note this is *not* a read-only
pass — a reviewer repairs what it finds and stamps `reviewed:` — so two reviewers can land on the
same shared concept page. That is fine precisely *because* of compare-and-swap: a collision costs
one re-merge, not a lost fact. (Earlier doctrine called this pass read-only. It stopped being read-
only when review became detect-and-repair.)

**Not safe, and CAS cannot fix it: synthesis.** Two synthesizers both search, both find nothing,
and both create the page under near-duplicate slugs. There is no conflict for CAS to detect — the
loss is two pages where there should be one. It is a single bounded pass; keep it serial.

**Part ingest CAN run in parallel — but only with `--claim`.** `wikillm next` answers "what is
next", the same answer for every caller, so N workers would take the *same* part: duplicated work,
and each creating the same concept under a slightly different slug. That is the duplicate-page loss
above, and CAS cannot catch it. `wikillm next --claim` (`wiki_claim_part`, `wikillm.claim_part`)
leases a part per worker instead, under the same lock CAS uses:

### Run a POOL, not a batch — the shape matters more than the count

### The contract: run it your way, finish the whole list

The engine does not run your agents — **it starts no processes at all.** You decide the shape:
sub-agents, a shell loop, a job runner, your own client. It guarantees one thing instead, and
holds you to it: **every file staged under `raw/` gets processed.**

**Told how many agents to use? Run that many. Told nothing? Run one.**

**The ingest is AUTONOMOUS.** Never stop to ask how to proceed once it has started, and never
offer a reduced pass. A `sources` page with no knowledge page citing it is a receipt: the engine
counts it as un-ingested and hands it straight back, so "summary only" does not finish the job
faster — it does not finish it at all. That is the only branch.

```bash
export WIKILLM_LOOP=1   # "a loop is driving" — without it `next` answers with START THE LOOP

# SEQUENTIAL — the default when no number was given.
# `next` walks parts, THEN the tail (fix-lint, synthesis, fidelity), and only then exits
# non-zero. Do not gate this on `status`: status exits 0 once INGESTION is done, which is
# before the tail, so a `status && break` guard ends the run with syntheses empty and every
# source unreviewed. Nothing reports that afterwards -- the wiki looks finished.
# Branch on the exit code INSIDE the loop. `$?` after `done` is the BODY's status, so a
# degraded finish is unreadable there -- and `wikillm status` cannot stand in for it: status
# exits 0 once CLAIMING may stop, which is BEFORE the tail, so a tail phase that gave up
# reads as success. Measured on a real run: `next` exited 5, `status` exited 0.
while :; do                                    # serial tail -- the phases AFTER ingest
  step=$(wikillm next <root>); rc=$?
  [ $rc -eq 5 ] && { echo "DEGRADED: see wikillm lint <root>" >&2; break; }
  [ $rc -ne 0 ] && break                       # 1 = finished CLEAN
  <ONE fresh agent> "$step"
done

# PARALLEL — N was given. N independent loops, no barrier, each rejoining at once.
for i in $(seq 1 N); do
  ( while :; do
      step=$(wikillm next <root> --claim --wait 60); rc=$?
      [ $rc -eq 4 ] && continue                     # all leased — retry, NEVER exit
      [ $rc -eq 1 ] && break                        # complete
      [ $rc -eq 5 ] && { echo "DEGRADED: wikillm status <root>" >&2; break; }
      [ $rc -ne 0 ] && break                        # a real error
      <ONE fresh agent> "$step"
    done ) &
done
wait                                                # the ONE barrier
while :; do                                    # serial tail -- the phases AFTER ingest
  step=$(wikillm next <root>); rc=$?
  [ $rc -eq 5 ] && { echo "DEGRADED: see wikillm lint <root>" >&2; break; }
  [ $rc -ne 0 ] && break                       # 1 = finished CLEAN
  <ONE fresh agent> "$step"
done
```

```powershell
$env:WIKILLM_LOOP = "1"   # "a loop is driving" — without it `next` answers with START THE LOOP

# PowerShell. Start-Job is the detachment primitive. In the --claim loop test $LASTEXITCODE,
# never the captured stdout: on exit 4 the message goes to stderr, so `while ($s = ...)`
# sees "" and stops. The serial tail below MAY use that form -- plain `next` has no exit 4.
1..N | ForEach-Object { Start-Job {
  while ($true) {
    $s = wikillm next <root> --claim --wait 60
    if ($LASTEXITCODE -eq 4) { continue }
    if ($LASTEXITCODE -eq 1) { break }
    if ($LASTEXITCODE -eq 5) { Write-Error "DEGRADED: wikillm status <root>"; break }
    if ($LASTEXITCODE -ne 0) { break }
    <ONE fresh agent> "$s"
  } } }
Get-Job | Wait-Job                                  # the ONE barrier
while ($true) {                                  # serial tail -- the phases AFTER ingest
  $s = wikillm next <root>
  if ($LASTEXITCODE -eq 5) { Write-Error "DEGRADED: see wikillm lint <root>"; break }
  if ($LASTEXITCODE -ne 0) { break }              # 1 = finished CLEAN
  <ONE fresh agent> "$s"
}
```

#### "…with N subagents" — you spawn every worker; the engine tells you how many

N is the number the user gave you. If they gave no number, N is 1.

**Do not use a workflow engine, an orchestration DSL, or a plan-and-execute layer.** An agent asked
for 8 subagents built a dynamic workflow instead; it crashed before one part was claimed.

**Workers never spawn anything. Only you spawn.** A worker that spawns its own replacement works
most of the time and then hits a worker with no sub-agent tool, whose chain ends and is never
noticed — measured on a real run. Every worker must be spawned by you directly.

**The worker prompt** — spawn each worker with **exactly this text**, with `<root>` replaced:

> 1. Run `wikillm next <root> --claim --wait 60`.
> 2. If the exit code is 4: run the SAME command again. Repeat until you get a different exit
>    code. Exit 4 means parts remain but other workers hold them all. It does NOT mean stop.
> 3. If the exit code is 1 or 5: reply `DONE`. Stop.
> 3b. If the exit code is 2: the run is MISCONFIGURED and no worker can proceed. Reply with
>    the command's stderr VERBATIM, prefixed `BLOCKED:`. Do NOT reply `DONE` -- exit 2 is not
>    a finished queue, and nobody else can see this message. Measured: two workers read exit 2
>    as `DONE`, the orchestrator reported success, and 137 units were never touched.
> 4. If the exit code is 0: do exactly what the printed step says. Do ONE part. Do not run
>    `wikillm next` again.
> 5. Run `wikillm slot-free <root> <the part path from step 4>`. THIS RELEASES YOUR SLOT.
>    Skip it and that part stays leased for 30 MINUTES: the other workers get exit 4 on
>    every claim and the pool collapses to one effective worker. Measured on a 137-unit
>    run -- 3 workers asked for, 1 doing anything, 3 parts parked.
> 6. Reply with the part path you did. Do not spawn any sub-agent.

**Your three steps. Do them in this order and repeat.**

**Step 1 — start.** Spawn N workers with that prompt.

**Step 2 — the ONLY place you decide to spawn.** Run this command, and obey its first line:

```bash
wikillm status <root> --jobs N --alive K
```

`N` is the pool size you were asked for. `K` is your live worker count, and **`K` is read, never
remembered.** Read it from your harness's own agent listing at the moment you poll. A tally you
incremented as you spawned is not a count, and neither is your harness's own "waiting for N
background agents" line — both were measured wrong on the same run. On Claude Code, run this
first, every time, and count only the rows under `Subagents` whose state is `running`; the
`Peer sessions` rows are other people's sessions, not your workers:

```
ListAgents
```

You never subtract: the engine does the arithmetic and prints the number. Run this **on every
worker reply, and also every 60 seconds even when nothing has replied** — the timer is what
refills the pool after a worker dies silently or a reply is lost.

| First line | Do this |
|---|---|
| `SPAWN 3 MORE WORKER(S)` | Spawn exactly 3 workers with the prompt above. |
| `SPAWN 0 — all N slot(s) are working` | Spawn nothing. Wait 60 seconds. Run it again. |
| `COMPLETE — SPAWN NOTHING` | The ingest is done. Go to step 4. |

**Do not spawn from anywhere else.** A worker's reply tells you a slot is free; it does not tell
you to start one. Two independent spawn triggers for one finished part is how a pool of 2 became
9 in an hour: the reply said spawn one, the 60-second poll said spawn one, and both were obeyed.

**If your harness offers no live agent listing, omit `--alive`** and the engine estimates. The
estimate remembers what it already told you, because it cannot see processes: a worker spawned but
still starting holds no lease and is invisible to it, so without that memory every poll during a
slow model load re-prescribes the same missing worker.

**A remembered `K` is worse than no `K` at all.** The estimate is conservative and self-correcting;
a tally is confident and wrong, and the engine trusts `--alive` completely. Measured on a 138-part
run: the orchestrator polled `--alive 4` from its spawn tally with exactly one worker alive, the
engine correctly computed `SPAWN 0` from that number, and the pool sat at 1 for ten minutes while
134 parts stayed unclaimed. It also told the user "4 workers are currently active". Nothing was
ignored and no command was skipped — the input was a memory instead of a reading.

`status` prints `N being worked now` on the same screen as the verdict, and names the gap when your
`K` sits above it. A `K` well above the lease count is fine right after a spawn and stale otherwise:
**re-read the listing, do not spawn against a number you doubt.**

**Never write a worker count you did not just read.** "4 workers are currently active" is a claim
about live state; if a listing did not just produce that number, say the count is unknown instead.

Same problem at the other end, and it is why a pool asked for 8 was measured running at 11: a
worker's lease stops counting the moment its part reads as done, while the worker is still there
writing its reply. Its prompt tells it to run `wikillm slot-free` before replying; one that never
does is held for 90 seconds and then replaced. **Do not spawn on a `SPAWN 0` you disagree with** —
the engine is holding a slot it is unsure about, and the next poll resolves it either way.

An orchestrator doing this job replied "one of the sub-agents has finished; I am continuing to
monitor" and spawned nothing — it was not ignoring the reply, it was describing it. Run the
command, obey the first line, then write.

**Step 3 — only after `COMPLETE`.** Run `wikillm next <root>` repeatedly, one at a time, until it
prints nothing. That is the tail: fix-lint, synthesis and fidelity review, which must not run in
parallel.

**Never stop while `wikillm status <root>` exits 5.** Exit 0 is the only thing that ends the
ingest.

**Obey the `!` lines `status` prints — each one names the command that clears it.** The most common
is `wikillm repin <root>`: units counted done by FILENAME match rather than by a `source_file:`
pin. It pins every page it can name unambiguously and lists the ones a human has to choose between.

**One part per worker.** A worker cannot clear its own context, and one part costs ~101,000
tokens on real sources (`wikillm budget <root>` prints it for this wiki). A worker that does a second part is over the limit where accuracy falls
off. A new worker is the only way to get a fresh context.

**Before you start, say the size.** Run `wikillm status <root>` and tell the user how many units
there are and that you will keep going until it exits 0. 1,900 units at 8 at a time takes hours,
and a long silence should read as progress rather than a hang.

### Do NOT build a barrier



**Do NOT spawn N workers and wait for all N before handing out more.** That is a barrier: every
cycle costs `max(N durations)` instead of the mean, and each worker that finishes sits idle
watching the slowest one. With N=4 and one slow unit in each round, three quarters of the pool is
parked. This is the default shape when an orchestrator agent spawns N sub-agents from inside its
own turn and awaits them — so if that is your harness, the loop must move **out** of the agent's
turn (background processes, a job runner, a thread each), not into a bigger batch.

**Your harness's sub-agent tool is NOT a pool.** A sub-agent that returns is GONE — nothing
re-spawns it — so N sub-agents give you N lives, not N workers, and the number only ever falls:
8 -> 7 -> 6. Awaiting them in your turn makes you the barrier. Observed, three times: a run asked
for 8, and the operator watched it decay one worker at a time while 1,810 parts sat claimable.
The engine was handing out work the entire time; nothing was asking for it.

Nor is the fix "tell each sub-agent to keep going". Observed in the same run: one sub-agent given
that instruction ran **1h 0m 2s** and ingested **14 sources in a single context** — the 32K
collapse, in one worker, and its fourteenth page is worth far less than its first. A worker takes
ONE part and returns, in minutes.

So: if a sub-agent tool is your only concurrency primitive, spawn a replacement the instant each
one returns and never wait for the batch. If you have a shell, use the loops below instead — that
is the shape that actually holds N.


The invariant, whatever your harness provides:

1. **N independent loops.** Each one repeats: claim a part → run an agent on that prompt → claim
   again the moment it returns. No worker ever waits on another.
2. **A FRESH agent per part.** Never reuse one agent across parts to avoid the spawn cost: a part
   costs most of the working window, and a second part on top of it is the accuracy collapse past
   ~32K this whole design exists to avoid. The pool is at the *process* level for this reason —
   it is also why "just let the worker keep going" is not the fix.
3. **No coordination between workers.** Leases give mutual exclusion and CAS makes merges safe.
   Workers never talk to each other, so a loop needs no knowledge of the others.
4. **Exactly one barrier, at the end.** When every worker reports `drained`, and only then, run
   the tail phases ONCE, serially. Synthesis N-up is the unrecoverable loss described above.

**`drained` and `all_leased` are different answers.** `all_leased` means parts remain but the
other workers hold them all — it is temporary, because every lease expires. A worker that stops
there never rejoins: the pool shrinks 4 → 3 → 2 → 1, and a part whose lease later expires has
nobody left to pick it up. Only `drained` is terminal.

| surface | claimed | parts remain, all leased | every part done |
|---|---|---|---|
| CLI | exit 0, prompt on stdout | **exit 4** — retry, do not stop | exit 1 — stop |
| MCP | `status: "claimed"` | `status: "all_leased"` | `status: "drained"` |
| SDK | `Claim.status == CLAIMED` | `== ALL_LEASED` | `== DRAINED` |

`--wait N` (CLI) / `wait: N` (MCP/SDK) blocks up to N seconds for a part to free instead of
answering `all_leased`, polling every 10s. It is what keeps the pool full without every loop
implementing its own backoff, and it collapses the loop to one condition — keep going until
`drained`:

**The loop must branch on the exit code — `while step=$(...)` is WRONG here.** It tests the
command substitution's status and exits on *any* nonzero, so exit 4 kills the worker exactly like
exit 1 and the whole distinction is invisible: the pool shrinks 4 → 3 → 2 → 1 with parts still
pending.

`--wait N` is **backoff, not a deadline.** It blocks only on `all_leased` — a real claim or
`drained` returns at once — and polls internally every 10s. Its whole job is to stop the exit-4
branch becoming a tight spin: with `--wait 0` the call returns instantly, so `continue` would
re-run a full lint every iteration, and at ~1.8s per lint on a 1,000-page wiki the tail goes
lint-bound instead of work-bound. Any non-zero value fixes that. 60 keeps control returning to
your loop often enough to stop or observe a run; the loop retries either way, so a starved worker
waits as long as it needs to regardless of the number.

```bash
export WIKILLM_LOOP=1   # "a loop is driving" — without it `next` answers with START THE LOOP

# POSIX shell. 4 detached loops, no barrier: each rejoins the instant its agent returns.
for i in 1 2 3 4; do
  ( while :; do
      step=$(wikillm next <root> --claim --wait 60); rc=$?
      [ $rc -eq 1 ] && break         # finished CLEAN
      [ $rc -eq 5 ] && { echo "DEGRADED: see wikillm lint" >&2; break; }
      [ $rc -eq 4 ] && continue      # parts remain, all leased — keep trying, do NOT exit
      [ $rc -ne 0 ] && break         # a real error
      <your agent> -p "$step"
    done ) &
done
wait                                                   # the ONE barrier
while :; do                                    # serial tail -- the phases AFTER ingest
  step=$(wikillm next <root>); rc=$?
  [ $rc -eq 5 ] && { echo "DEGRADED: see wikillm lint <root>" >&2; break; }
  [ $rc -ne 0 ] && break                       # 1 = finished CLEAN
  <your agent> -p "$step"
done
```

Plain `next` (no `--claim`) exits 0, 1 **or 5**, so the serial tail branches on the code like the
workers do. `while step=$(...)` stops on all three but cannot report which: after `done`, `$?` is
the loop BODY's. And `wikillm status` cannot stand in — it exits 0 once CLAIMING may stop, which
is BEFORE the tail, so a tail phase that gave up reads as a clean finish. Measured on a real
3-worker run: the tail printed FINISHED DEGRADED and `status` still exited 0.

```powershell
# PowerShell. Start-Job is the detachment primitive. Test $LASTEXITCODE, never the captured
# stdout: on exit 4 the message goes to stderr, so a `while ($s = ...)` loop sees "" and stops.
1..4 | ForEach-Object { Start-Job {
  while ($true) {
    $s = wikillm next <root> --claim --wait 60
    if ($LASTEXITCODE -eq 1) { break }          # drained
    if ($LASTEXITCODE -eq 4) { continue }       # all leased — keep trying
    if ($LASTEXITCODE -eq 5) { Write-Error "DEGRADED: see wikillm lint"; break }
    if ($LASTEXITCODE -ne 0) { break }
    <your agent> -p "$s"
  } } }
Get-Job | Wait-Job                                     # the ONE barrier
```

No shell at all (MCP-only, or an SDK embedder)? Same invariant: N threads or processes, each
calling `wiki_claim_part` / `wikillm.claim_part` in its own loop, stopping only on `drained`.

Leases expire (`--lease-seconds`, default 1800), so a worker that dies releases its part rather
than stranding it. Note the tail cost: a worker waiting on a *dead* worker's part waits out that
lease, so at the very end of a long run `--wait` can sit for up to `--lease-seconds`. Shorten it
if a stalled tail matters more than tolerance for slow parts. `--claim` only ever hands out a
**part**; the tail phases run once, serially, through plain `next`.

The cost of parallelism is ordering: units are sequenced dependencies-first so later ones merge
into pages earlier ones wrote, and running N-up weakens that — a merge whose dependency has not
landed yet creates a page instead of folding into one, and a conflict costs a re-draft. That is a
quality/throughput trade, not a safety one. Serial is the higher-fidelity default; reach for
`--claim` when the unit count makes serial impractical (at ~5 min/part, 1,800 units is ~150 hours
serial and ~19 at 8-way).

## What each part does (`schema/ingest-part.md`)

Search with `limit: 5` and no bodies, `wiki_read_page` the one page it is about to write, then fold
its knowledge into **one section** with `wiki_edit_section`, carrying `base_version`.

**Section-scoped merge is the default, and it is both cheaper and safer.** Cheaper because output
is O(section) rather than O(page) — and since a merge rewrites the page every time the page has
grown, whole-page merging costs more on every successive pass. Safer because the sections the agent
is *not* editing are preserved by the engine rather than retyped from memory: the page-level shrink
guard cannot see one section being quietly blurred, but splicing makes that loss impossible.

`wiki_write_page` remains for creating a page, adding a section, or restructuring across sections.

The rationale, kept here so the part protocol stays short:

- **`include_body: true` is the wrong tool for a merge.** It attaches a whole page for *every* hit,
  most of which are never written. Searching without it and reading the one target is strictly
  cheaper, which is why a body over the merge ceiling is *omitted* rather than truncated — a
  partial page cannot be folded losslessly, so it is better to make the caller ask for it.
- **A hit is relevance, not identity.** Folding one page's content into another because a search
  returned it is silent knowledge loss, and the engine cannot detect it.
- **Writing without `merged: true` costs a second draft.** The `needs_merge` reply hands back the
  whole body anyway; you just drafted the page twice. That is the single biggest waste in an ingest.
- **A merge is not a compression pass.** Rewriting at a lower level of detail than the page already
  has erodes it pass over pass — the same "last writer wins" loss, now inside one page. The engine
  rejects a shrinking merged body and warns on a dropped citation; fix the body, don't dismiss it.

## After every part: the remaining phases

`wikillm next` emits each of these when its turn comes; they are listed here so you know what the
loop is doing.

4. **Cite** — every non-source page links at least one `[[sources/...]]`.
5. **Synthesize**, one whole-wiki pass. Per-part ingest fills `sources/`, `concepts/` and
   `entities/` but never `syntheses/`: no single part's agent can see a theme that spans sources.
   Discover themes by **searching**, not by reading the wiki. A synthesis earns a page only when it
   *connects* several pages into a statement none of them makes alone — a comparison, a trilemma, a
   cross-layer chain. Restating one existing page is not a synthesis. Keep it to a handful.
6. **Publish gate**, both halves:
   - **Lint** — `wikillm lint --fix`; it exits 0 only when no error remains and every unit is
     ingested. `--strict` additionally lists the judgement calls, which do not gate.
   - **Fidelity review** — re-read the source against the pages written and confirm the key
     knowledge survived. Do it as a **fresh pass** so no one grades their own draft, and stamp
     `reviewed: <date>` on the sources page when done. In a single-model batch loop the reviewer is
     the same model with a fresh context, which is weaker than a genuinely independent
     reviewer. That is a known limit of the pass, not a step: the run does not pause for anyone
     to check it.
7. **Prune** — merge duplicates into one page and leave a `[[link]]` from the loser's subject.
   **Never delete a page**: an ingest runs unattended, there is nobody to flag it to, and no
   later pass can recover what a delete removed. There is no delete command. A page whose PATH
   is wrong needs `wikillm rename <root> <old> <new>`, which moves it and carries its inbound
   links; it refuses rather than overwrite an existing destination.

## Over-grown pages

A page over 12,000 chars is flagged by lint as too large to merge into. **`wikillm lint --fix`
splits it for you** — losslessly, into a parent that keeps the overview and children that own the
detail, `[[...]]` between them, citations carried into both. Page count rising is the correct
outcome. You do not need to do this by hand, and there is no command that lets you: an
agent-callable page split would be an agent-callable page *shrink*, which is the one thing
`merge_shrink` exists to prevent.

**Never condense such a page yourself.** `merge_shrink` rejects a shrinking body and
re-compression is exactly what `schema/CLAUDE.md` forbids, so a hand-shrink is refused and you
will have spent a turn on a write that cannot land. Run the fix instead.

That threshold is fixed, not derived from `--window`: lowering it would make existing legal pages
retroactively unmergeable with no legal move available, since a merge may not shrink them back
under. The window only tightens what *search* will inline, which is always recoverable with
`wiki_read_page`.
