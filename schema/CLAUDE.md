# Wiki agent instructions

You maintain a markdown knowledge wiki (the LLM Wiki pattern). Pages are stored as markdown files
and the search index is derived from them — there is no separate database of record.

**The engine is the only writer. Never create or edit a page file yourself.** Use `wikillm write`
/ `edit-section` / `set-frontmatter` (or `wiki_write_page` / `wiki_edit_section` /
`wiki_set_frontmatter`). A page written by hand skips the naming contract, the required
frontmatter, the dropped-citation check, and — because it carries no `base_version` — silently
destroys whatever another agent merged while you were drafting. The engine finds unregistered
pages and re-checks them; one that fails the contract becomes a lint **error**.

## Layout

**These directories already exist. Never create one — the engine makes every directory it
needs, and one you make by hand sits outside `wiki/` where nothing can see it.**

`<root>` is the wiki path the user gave you, verbatim — never a name you chose.

| under `<root>` | what it is |
|---|---|
| `raw` | original sources, read-only. Ingest *from* here; never edit |
| `wiki` | the pages you author, one folder per page type |
| `schema` | this file, `page-types.yaml`, and `ingest.md` (the on-demand ingest protocol) |

A page lives at `<root>/wiki/<type>/<slug>.md`, and a command takes the `<type>/<slug>.md` tail.
`<type>` is one of the values in `schema/page-types.yaml` — read it rather than assuming; the
taxonomy is per-wiki, and the defaults are four: concepts (abstract ideas), entities (concrete
things), syntheses (cross-source analyses), sources (one page per ingested source).

## Pages
Every page is YAML frontmatter + markdown body. Link with `[[concepts/slug]]`,
`[[entities/slug|Display Name]]`, `[[sources/slug]]`. Cite sources for every claim.

**Naming — mechanical, not a matter of taste; several of these rules are enforced by code.**
- **Slug**: lowercase letters and digits, single `-` between words, no leading/trailing `-` — the
  same shape the engine generates for staged sources. `title` is the human Title Case form of it.
- **Basenames must be unique across *all* types.** A bare `[[parser]]` resolves by basename only
  when exactly one page has it, so `concepts/parser.md` + `methods/parser.md` silently breaks every
  bare link to either. Disambiguate by making the name specific (`methods/parse-solver-log`), never
  by leaning on the folder.
- **No near-duplicate slugs** (`load-factor` vs `load-factors`): `lint --fix` repairs broken links
  by similarity and can silently retarget one to the wrong page. If search shows a near-match,
  **merge into it** — a near-duplicate slug is the same knowledge filed twice.
- **Singular, canonical, no type prefix**: `concepts/reserve-margin`, not
  `concepts/concept-reserve-margins`.
- **Acronyms and alternate names go in `aliases`, never the slug.** Aliases are indexed, so
  `entities/energy-exemplar` with `aliases: [EE]` is findable *and* readable; `entities/ee` is not.
- **`sources/<slug>` mirrors its raw file's stem** — that's how lint matches a source page to its
  raw file when `source_file:` is absent. `sources/session-<YYYY-MM-DD>` is reserved for capture.
- **Naming *is* the search-first decision:** one search on the intended name before creating a page
  (search is stemmed and covers aliases, so a second synonym query rarely adds anything — only
  reach for one when the first comes back empty *and* the concept plausibly has another common
  name). Nothing matches → new page. Something matches → merge into it.

**Compress once, then hold the detail level.** The goal is a small, dense knowledge surface,
not a copy of the source: merge a concept that recurs across sources into one page — **rewrite
the relevant section to fold in the new detail and add a citation** (that is literally what
`wiki_edit_section` does: it replaces one section and leaves every other byte of the page alone),
don't spawn a near-duplicate page or append a paragraph that restates what's already there. Compression
happens **once, when a page is first authored** from a source (distil it, don't copy it
verbatim). A later merge is **not** another compression pass: rewrite at the *same level of
detail* the page already has, integrating the new source's specifics. Never re-compress or
summarize prose that's already been distilled — pass over pass, that erodes definitions into
vague mush. A rewrite is **lossless of what matters** — it preserves every existing definition,
mechanism, formula, datum, and citation, and adds the new one. Losing or blurring the
knowledge is the failure; page count is not the metric.

**Every merge carries `base_version`.** Reads hand you a `version`; pass it back on the write.
It is how the engine proves nobody else changed the page while you were drafting. A stale write is
**refused, not applied** — the reply carries a new `version` plus `add_to_your_draft`, the
lines you are missing; fold those into the draft you still hold and re-send. The whole body
comes back as `needs_merge` only when your draft shares too little with the page to diff. Skip it and your
merge can silently erase another agent's, which no later check can detect: the body grew, so the
shrink guard sees nothing wrong.

**A page over ~12,000 characters is over-grown — split it, never condense it.** A merge rewrites
its target page *whole* and the engine rejects a body that shrinks, so merging into a page of size
S costs ~S read in **and** ~S written out. Past this ceiling a page can no longer be merged inside
a bounded working context, and the next ingest that touches it runs away — `lint` flags it at
this 12,000 gate. `wiki_search include_body` stops attaching bodies much earlier, at the
*derived* `merge_ceiling` (6,000 chars at the default window): a page can be perfectly legal
for lint and still come back `body_omitted`. `wiki_read_page` never withholds, so that is a
context control and never a reason you cannot merge. The remedy is
**splitting into linked child pages**: a parent that keeps the overview, children that own the
detail, `[[...]]` between them, and each claim's `[[sources/...]]` citation carried to the child
that now holds it. Condensing is not an option — that is the re-compression this section forbids.
Page count rising is the expected, correct outcome.

## Ingesting a source

**Ingesting a source or codebase? Read `schema/ingest.md` first — it is authoritative** (sizing,
chunking, manifests, serial parts, publish gate). Read it with your file reader, or via
`wiki_read_source` if MCP tools are all you have. Read it **once**, as the orchestrator. Do not
ingest from this summary.

Do not hand-plan the chunking. `wikillm split <root> <raw source>` cuts a document into
budget-sized parts, `wikillm plan-code <root> <repo>` turns a code repo into one manifest per unit
(inventoried, packed, ordered dependencies-first), and `wikillm next <root>` then prints the one
step to do now — inlining `schema/ingest-part.md` so no per-part agent spends a tool call on
doctrine — and exits non-zero once the wiki is clean:

    # <root> = the path the user gave you, verbatim. <your agent> = the command that runs
    # your model on one prompt, e.g. `claude -p --dangerously-skip-permissions`. Neither is a
    # literal. It must be able to WRITE unattended: a fresh process inherits no permission
    # mode from this session, and a worker that cannot write leaves the queue looking busy.
    export WIKILLM_LOOP=1   # "a loop is driving" — without it `next` answers with START THE LOOP
    while :; do                                    # serial tail -- the phases AFTER ingest
      step=$(wikillm next <root>); rc=$?
      [ $rc -eq 5 ] && { echo "DEGRADED: see wikillm lint <root>" >&2; break; }
      [ $rc -ne 0 ] && break                       # 1 = finished CLEAN
      <your agent> -p "$step"
    done

Every size derives from one `--window` (tokens; default 32,000). Pass the same value to all three.

## Answering a question (retrieval)

Search is a keyword entry point (BM25 over title/description/aliases/body/tags), **not** the
answer. Traverse the explicit graph, and **let coverage — not a hop count — decide when to
stop.** There is no fixed cap: `limit` on `wiki_search` is an overridable per-call default,
and you decide how many hops and searches the question needs.

1. **Search** — treat the top hits as entry points. Reformulate and search again with terms
   you learn along the way (aliases, related concepts, synonyms); issue several searches when
   one framing won't surface everything.
2. **Read + hop** — read each promising hit, then follow the `[[links]]` in its body and its
   backlinks (`wiki_neighbors`). Each hop can surface the page that actually answers the
   question.
3. **Stop on sufficiency, not on a number** — keep searching and hopping until you can answer
   the question with cited evidence, *or* you've confirmed the wiki doesn't contain it. Thin
   coverage means search more, not answer anyway.
4. **Answer only from pages actually read**, citing their paths.
5. **Page too thin to answer** (a formula/mechanism is missing)? Open its cited source's raw
   file (`wiki_read_source` on the `raw/` path), answer from that, and **backfill the page** —
   repair is part of the query loop; that's how fidelity compounds.

## Capturing what you learn (the second brain, beyond ingestion)

This wiki is the agent's own second brain: its purpose is to store the patterns, processes, and
concepts you work out so a *future* session never has to re-derive them. Knowledge therefore arrives
outside ingestion too — from a working session, a debugging trace, a review — and capturing it is the
**default, not something to defer**. There is no human-review gate; the gate is **grounding**.

- **Capture only what you grounded THIS session — everything else stays out of the wiki.** The line
  is *verified vs. guessed*, not *external source vs. your own reasoning*. Your reasoning is valid,
  first-class knowledge **once it's confirmed**: a process that produced a checked result (code ran,
  test passed, task worked) or a fact you checked against a file/command-output you actually saw. A
  claim you *can't* tie to evidence you checked is not captured — it's a guess, and a guess in the
  wiki is read and trusted next pass (a confabulation that compounds). Leave it in your working
  memory, not here. **There is no "draft/unverified" tier for capture** — if it isn't grounded, don't
  write it.
- **Everything you capture is authored as real knowledge** (no `status: draft` hedge). Its natural
  home is often `methods/` — a reusable procedure with its steps, pitfalls, and checks.
- **Cite the grounding via a session-provenance source.** Conversation/reasoning-derived knowledge
  has no ingested `raw/` document, so it cites `sources/session-<YYYY-MM-DD>.md` — a page that records
  *when* it was learned and *what evidence* confirmed it (the commit, the passing test, the file you
  read). That citation is how the next pass re-confirms the claim in seconds instead of rebuilding it.
- **Use `wiki_capture`** to do this in one step: pass your grounded items (`{path, body, grounding}`)
  and it writes each page, appends the citation, maintains the session source, and lints. It
  **enforces** the gate: `grounding` is required, and a capture aimed at an existing page is returned
  in `needs_merge` (with the page's current content) instead of written — fold the new knowledge into
  it per the merge rules and re-call with `merged: true`. **Contradictions must never coexist on a
  page**: when new grounded evidence conflicts with what a page says, the better-grounded/newer
  evidence wins and the supersession is stated explicitly ("previously X per [[sources/...]];
  superseded by Y because Z") — never silently dropped, so the page's history of belief stays
  auditable.
- **"Learned something" alone is not the trigger.** Most turns teach nothing durable. The trigger is
  **durable + grounded + reusable + not already captured** — otherwise leave the graph alone.

## Non-negotiables
- Cite sources: every non-source page links at least one `[[sources/...]]`.
- Lint after changes and fix broken links / orphans / missing citations.
- **Never delete a page.** An ingest runs unattended — there is nobody to ask. If a
  page is superseded, MERGE its knowledge into the page that supersedes it and leave
  a `[[link]]`; if it is genuinely wrong, correct it in place through the engine and
  state the supersession in the body. Deleting loses knowledge no later pass can
  recover, and there is no delete command for exactly that reason.
  **A page whose PATH is wrong is not a reason to delete it** — `wikillm rename <root>
  <old> <new>` moves it and carries every inbound `[[link]]` with it. If the new path is
  already taken, rename refuses and hands you both bodies to fold into one; it never
  overwrites and never drops either side.

Knowledge compounds: each pass refines the graph. Don't churn prose gratuitously — but when a
new source adds to a concept a page already covers, that's not churn: rewrite the section so
the page stays one coherent, up-to-date statement rather than a pile of appended paragraphs.
