# Trajectory Studio: streaming JSONL viewer/editor SPA

Date: 2026-07-03
Status: draft (user was AFK during brainstorming; assumptions below need confirmation)

## Problem

Trajectory and training-data JSONL files under `trajectories/` are too large for
editors or `jq` round-trips: individual lines reach 7.5MB (raw RLM iteration
records embed the full growing prompt), files reach 100MB+ (gzipped raws), and
the tree totals ~10GB. There is no way to browse a run's iterations, inspect a
KTO pair, fix a bad record, or delete a poisoned example without hand-written
one-off scripts.

## Assumptions (made during AFK brainstorming, confirm or redirect)

1. Primary use is BOTH raw-trajectory debugging and SFT/KTO curation/editing.
2. Backend is stdlib-only Python (no new deps in the pinned training venv).
3. Edits write atomically in place with a `.bak` of the prior version.
4. Frontend is a single self-contained HTML/JS/CSS file, no build step.
5. `.jsonl.gz` files are browsable read-only; editing requires plain `.jsonl`.
6. Plain `.json` files (orpo pairs, results) are out of scope for v1.

## Goals

- Browse every `.jsonl` / `.jsonl.gz` under `trajectories/` without ever
  loading a whole file into RAM (server or browser).
- Render the three record dialects with purpose-built views:
  - **raw trajectory**: `metadata` + `iteration` records - iteration timeline
    with per-iteration time, response, code blocks, and "new messages only"
    prompt delta (consecutive iterations repeat the prior prompt; only the
    tail is new).
  - **KTO**: `{prompt, completion, label}` - conversation view + label badge.
  - **SFT messages / generic**: conversation view when a messages array is
    detected, raw JSON tree otherwise.
- Edit: replace a record (validated JSON), flip a KTO label, delete a record.
- Stream to disk on save: splice-copy untouched byte ranges, atomic
  `os.replace`, `.bak` retained.
- TDD with pytest; read-only tests run against the real files in
  `trajectories/`, write tests against temp copies.

## Non-goals (v1)

- Multi-user/concurrent editing, auth (localhost, single user).
- Editing `.jsonl.gz` or plain `.json`.
- Full-text search across files (per-file record filtering only).
- Schema-aware form editing beyond the KTO label toggle.

## Architecture

New package `src/model_lab/studio/` (repo rule: nothing in root):

```
src/model_lab/studio/
  __init__.py
  __main__.py        # python -m model_lab.studio [--root trajectories] [--port 8765]
  server.py          # ThreadingHTTPServer + route dispatch, static serving
  jsonl_index.py     # LineIndex: byte offsets per line, lazy scan, LRU cache
  records.py         # dialect detection + record summarizers + field pointers
  editor.py          # splice_write: replace/delete line N via temp + os.replace
  static/index.html  # the SPA (vanilla JS, virtualized lists)
tests/
  test_trajstudio_index.py
  test_trajstudio_records.py
  test_trajstudio_editor.py
  test_trajstudio_api.py
```

### Streaming reads

`LineIndex` scans a file once (buffered, chunked - never `readlines()`),
recording the byte offset of each line start; offsets live in memory
(~8B/line; the biggest files have only thousands of lines). Gz files are
indexed by streaming decompression; random access re-streams from the start
(acceptable: gz raws are cold archives). Index entries carry `(offset, length)`
so record fetches are a single `seek+read`. Indexes are cached per
`(path, mtime, size)` and invalidated when either changes.

Large-field protection: record fetches return JSON with any string field
longer than `field_cap` (default 64KB) truncated and flagged
`{"__truncated__": true, "pointer": "/prompt/2/content", "total": 7572167}`;
the SPA lazy-loads full content in 256KB chunks via the field endpoint only
when the user expands that field.

### API (all JSON, all under localhost)

- `GET /api/tree` - recursive listing: path, size, mtime, line count
  (line count lazy: `null` until first index).
- `GET /api/file/{path}?start=N&count=M` - dialect + record summaries
  (index, byte size, type-aware one-line summary, e.g. iteration number +
  timing, KTO label, first user message prefix).
- `GET /api/record/{path}/{i}` - full record, large fields capped.
- `GET /api/field/{path}/{i}?pointer=/prompt/2/content&offset=0&length=262144`
  - chunked raw field content.
- `PUT /api/record/{path}/{i}` - body = new record JSON; validates parse,
  splices, returns new file stats.
- `DELETE /api/record/{path}/{i}` - removes the line.
- `POST /api/restore/{path}` - restore from `.bak`.
- Static: `/` serves `static/index.html`.

Path safety: every `{path}` is resolved and must stay under the configured
root; traversal or absolute paths are rejected with 400. Writes additionally
require the file to be a plain `.jsonl`.

### Streaming writes

`splice_write(path, line_no, new_bytes | None)`:
1. Create `path + '.tmp.<pid>'` in the same directory.
2. `sendfile`/chunked-copy bytes `[0, offset)`, write replacement line (or
   nothing for delete), copy `[offset+length, EOF)`.
3. Flush + fsync, rename existing file to `path + '.bak'` (replacing any
   previous `.bak`), `os.replace(tmp, path)`.
4. Invalidate the cached index.

Concurrent-edit guard: the PUT/DELETE carry the `mtime+size` the client last
saw; mismatch returns 409 rather than clobbering an externally-modified file.

### Frontend (single file, vanilla)

Three-pane layout: file tree (left), record list (middle, virtual scroll,
fetches summary pages of 200), detail pane (right) with tabs:

- **View**: dialect-aware rendering - conversation bubbles by role, fenced
  code blocks (```repl highlighted), iteration timeline strip for raw files
  (bar width = iteration_time), KTO label badge with one-click flip,
  prompt-delta toggle (show only messages new vs. previous iteration).
- **JSON**: collapsible tree; truncated fields show size + "load full" button.
- **Edit**: textarea with the record's pretty-printed JSON, client-side parse
  check, save button (disabled until valid + changed); delete + restore-.bak
  buttons with confirm.

No frameworks; virtual scrolling and JSON tree are small hand-rolled
components (~200 lines total).

## Error handling

- Malformed JSONL line: record list shows a `parse-error` chip; View/Edit
  fall back to raw text so the bad line can be fixed or deleted.
- Interrupted write: tmp file is orphaned, original untouched (rename is the
  last step); stale `.tmp.*` are cleaned at server start.
- Huge single record in browser: field capping (above) keeps DOM payloads
  bounded; the JSON tab renders keys lazily.
- gz edit attempt: 400 with explanatory message.

## Testing (TDD order)

1. `LineIndex`: offsets/lengths correct on a synthetic file with exotic
   content (empty lines, unicode, no trailing newline), then on a real
   `raw/niah_*.jsonl` (5 lines, multi-MB lines) - assert `seek+read` at each
   offset round-trips `json.loads`.
2. `records.py`: dialect detection on real files from `raw/`, `sft/`
   (KTO + SFT), `leaves/`; summarizer output shape; pointer resolution +
   truncation caps.
3. `editor.py`: replace/delete middle line on temp copies; byte-identical
   untouched regions; `.bak` correctness; no-trailing-newline preservation;
   409 stale-check logic.
4. API integration: spin the server on an ephemeral port against a temp tree;
   exercise every endpoint including traversal rejection and gz read-only.
5. Manual/Playwright smoke of the SPA against real `trajectories/` data.

## Rollout

Run with `python -m model_lab.studio` from the repo root; prints the
URL. No systemd unit, no monitoring hooks (not an inference server; the
server log-shipping rule does not apply).

## Implementation deviations

- API uses query parameters (`/api/record?path=...&i=N`) instead of path
  templates - avoids escaping issues with nested file paths.
- KTO label flip is a dedicated server-side endpoint (`POST /api/kto_label`)
  so clients never round-trip truncated field content.
- `/api/tree` omits the spec's lazy per-file line count; totals appear once a
  file is opened.
- The JSON tab renders the capped record tree eagerly; the 64KB string caps
  bound the node count, so lazy key rendering proved unnecessary.
