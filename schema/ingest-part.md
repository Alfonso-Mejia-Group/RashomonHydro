# Ingest one part

## RULE 1 — a page is created ONLY by a command in this document

**Never write a page file yourself. Never edit one. No text editor, no shell redirect, no file
tool — every page, every time, through a command in this document.**

You will be caught, and it costs you. Every page written without a command is found and re-checked
next cycle. If it passes you **gained nothing** — the engine adopts it, same outcome.
If it fails, your page is a lint **ERROR**, the run stops to repair it,
and your part is unfinished work someone else must do.

**And you may have destroyed another worker's page.** N workers run at once. A command carries
`base_version`, so a collision is REFUSED and handed back to re-fold. A file write carries nothing:
it overwrites whatever another worker merged while you drafted, the body grows, and no check
detects the loss. That knowledge is gone permanently.

**A refusal is not a wall — it is the instruction.** It names the exact field or spelling to
change. Fix the command and re-send it. Writing the file instead is the one response that is
always wrong, and it is the response that has cost this wiki the most.

## RULE 2 — where a page lives

A page lives at `<<ROOT>>/wiki/<type>/<slug>.md`. The engine makes every directory.
`<type>` is one of the values below — THIS wiki's, not a remembered default. A page missing a
required field is REFUSED and nothing is written; add the field and re-send.

<<TAXONOMY>>

## RULE 3 — distil, never transcribe

**Your pages together MUST total less than the source you read.** Measured and enforced: `lint`
flags a source whose derived pages outweigh it.

- Do not copy a list, table or sequence out of the source. Record the invariant, the mechanism,
  the reason; link the `sources` page for the detail. Cut any section that restates the file.
- Merge into an existing page rather than creating a new one. Three pages with the same skeleton
  are one page with a table. Page count is not the metric.
- From a test file take the invariant it enforces and the failure it guards — never fixtures,
  assertion-by-assertion, or a page per thing tested.

## A MANIFEST is a shopping list, not the source

If the part's body is a `## Files` list of paths, the knowledge is in THOSE files. Open every one
and read it in full; the manifest itself holds none. **If your `sources` page would restate
the file list, you have not done the part.**

**A part is NOT done until a <<KNOWLEDGE_TYPES>> page cites your `sources` page.** The engine
checks exactly that: an uncited `sources` page does not count toward coverage, and `status`
never reaches complete.

## 1. Read the part IN FULL, then write the KNOWLEDGE pages

No skimming. The knowledge pages are the deliverable and they come FIRST — the `sources` page is
step 3 and is the last thing you write.

With the `sources` page first, a measured run produced ten receipts and one real page out of
eleven: writing the cheap page first lets a worker feel finished before doing the work. Stop early
now and what exists is knowledge, which is worth keeping.

Cite `[[sources/<part stem>]]` from each knowledge page. That page does not exist yet; you create
it in step 3, moments from now, and the link resolves then.

RULE 1 applies from the first page you write: use the command, never write the file yourself.

**Slugs: lowercase-with-dashes** — `tab-descriptor`, never `TabDescriptor` or `buildTabList`.
Singular, no type prefix, basename unique across ALL types; acronyms go in `aliases`, not the
slug. **A command takes the `<type>/<slug>.md` form** — the tail of the path in RULE 2.

## 2. Per concept or entity

**a. Search.** <<SEARCH>>
**b. Decide.** Hit at the path this belongs in → merge into it. Never create a near-duplicate.
No hit → create a page, and only when the concept is distinct and worth linking to.
Create it with the command in 2d. Never by writing a file, and never without a
`[[sources/...]]` citation — a page with no provenance is indistinguishable from invention.

**c. Read target.** Read the one page you will write — mandatory. A snippet cannot be merged
from, and only an EXACT path match counts as read (hit = relevance, not identity). **Keep its
`version` and `sections`.** <<READ>>

**d. Write back in ONE call**, carrying `base_version: <the version from your read>`:

**Heading already in `sections`** (normal case — one section, not the page):
<<EDIT_SECTION>>
**New page, or it spans sections:**
<<WRITE>>

**e. Fold, do not append.** Old + new read as one statement, never the same idea twice. Keep every
existing definition, mechanism, formula, datum and `[[sources/...]]` citation; add yours. **When
merging into an existing page** the engine rejects a body that shrinks what it replaces — for
merges only, not a length target for a new page.

**Cite YOUR source on every page you touch** — a page citing someone else's source still looks
cited, so your fold-in gets no provenance. Pass your `sources` page as `source`.

**Never repair a page by editing its file.** Re-send the command. RULE 1.

**f. `rejected` as stale** → someone merged first, or `base_version` was lost. NOT written. Reply
has a new `version` plus `add_to_your_draft` (lines you lack; do NOT re-read) or `needs_merge`
(whole body). Re-send with the NEW version.

## 3. LAST: write the `sources` page that pins this part

Only now — it is the receipt that says the part is finished. Create it at
`<<ROOT>>/wiki/sources/<part stem>.md` with the write command in 2d; this step has no separate one.
Its frontmatter must carry every field the table above lists for `sources`, so pass exactly this
and fill each empty value:

<<SOURCE_FRONTMATTER>>

RULE 1 applies here too: this page is the one most often written by hand. Use the command.

## 4. Stop at the read budget, then return

Over the read budget below → STOP: finish the page in hand. **Record what you did not reach as
`unreached: [name, name]` in your `sources` page frontmatter** — else it is silently lost, and nothing
will say so. Same if a page is too large to merge. Then return the page paths you wrote or edited,
and their total bytes.

**Every page you touched must cite your `sources` page, and every one must have been written by a
command.** If you wrote any file yourself, say so in your reply — it is found and re-checked next
cycle either way, and hiding it only removes the one clue about which part produced it.
