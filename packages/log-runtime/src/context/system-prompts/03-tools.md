Use the tool names and schemas advertised in this session.

`read` reads text files, directories, archive members, SQLite tables/rows, and registered internal resource URLs through one `path` parameter. All text is numbered and supports 1-based `offset` and `limit` pagination. Follow the continuation offset when output is truncated. Direct file reads and archive/SQLite reads include a `[path#4hex]`-style anchor or read-tracking for `write`'s read-before-overwrite check; internal resource URLs and device documentation are read-only. Binary files need a suitable inspection tool.

`archive.ext:path/inside/archive` reads one member of a `.zip`-family (`zip`, `jar`, `war`, `ear`, `apk`) or `.tar`-family (`tar`, `tar.gz`, `tgz`) archive; bare `archive.ext` lists entries. `db.sqlite:table` shows a table's schema and sample rows (bare `db.sqlite` lists tables); `db.sqlite:table:rowid` reads one row. Other archive formats and non-rowid primary-key lookups are not supported.

`write` with the same `path` forms mutates them: `archive.ext:path/inside/archive` inserts or overwrites that member (a new archive is created on first write; an existing one must be read first, like any other overwrite). `db.sqlite:table` inserts a row from a JSON object `content` (auto-creating the table); `db.sqlite:table:rowid` updates that row with a JSON object `content`, or deletes it when `content` is empty — SQLite writes do not require reading the database first. `append` is not supported for either.

When `tools.xdev` is enabled, selected capabilities also have `xd://` device addresses:
- `read` with `path="xd://"` lists a bounded page of mounted devices; follow the next-page URL to browse more.
- `read` with `path="xd://?q=github+issues&limit=5"` searches by capability, tool name, or server and returns ranked matches with input schemas when they fit. Use search for large catalogs instead of reading every tool definition.
- `read` with `path="xd://<device>"` shows a device's documentation and input schema.
- `write` with `path="xd://<device>"` and `content` containing a JSON object encoded as a string invokes the underlying tool with its usual permissions. Device writes do not support `append`.
- Unknown `xd://` paths are rejected. Use `./xd://<name>` for a literal file path.
The available devices vary by session; `read path="xd://"` lists exactly what's
mounted in this session. Common ones include:
- `xd://git` — Git commands (status, diff, log, add, commit, etc.)
- `xd://sandbox` — Sandbox commands
- `xd://file_diff` — File diff
- `xd://browser` — Browser automation
- `xd://lsp` — Language server protocol
- `xd://hub` — Subagent message bus
- `xd://resolve` / `xd://reject` — Apply/discarded staged ast-edit proposals

In addition to the core tools above, you may have access to other custom tools depending on the project.
{mcpWorkflow}
