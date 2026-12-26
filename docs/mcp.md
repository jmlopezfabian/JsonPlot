# As an MCP server

`jsonplot-mcp` lets any agent that speaks the
[Model Context Protocol](https://modelcontextprotocol.io) chart local CSV,
Parquet and JSON files. The agent writes a [contract](CONTRACT.md), never
plotting code, and gets the picture back in the conversation.

## Install

From a checkout of the repository:

```bash
uv tool install ".[mcp]"   # puts jsonplot-mcp on your PATH
```

With pip, `pip install ".[mcp]"`. Parquet support comes with it; add `seaborn`
for that backend. The server needs version 2.1 or later of the
[`mcp` Python SDK](https://github.com/modelcontextprotocol/python-sdk).

## Claude Code

```bash
claude mcp add jsonplot -- jsonplot-mcp --root /absolute/path/to/data
```

Add `--scope user` before the name to have it in every project. Without
installing anything, run it out of the checkout:

```bash
claude mcp add jsonplot -- uv run --directory /path/to/JsonPlot --extra mcp \
    jsonplot-mcp --root /absolute/path/to/data
```

## Claude Desktop and other clients

In `claude_desktop_config.json` (or your client's equivalent):

```json
{
  "mcpServers": {
    "jsonplot": {
      "command": "jsonplot-mcp",
      "args": ["--root", "/absolute/path/to/data", "--max-file-mb", "50"]
    }
  }
}
```

Desktop applications often do not inherit your shell's `PATH`; if the server
does not start, give the full path that `which jsonplot-mcp` prints as
`command`.

| Option | Meaning | Default |
| --- | --- | --- |
| `--root DIR` | a directory data may be read from; repeatable | the working directory |
| `--max-file-mb MB` | largest data file to read | 100 |

Pass `--root` explicitly. The server refuses to start when it would default to
the filesystem root, but any other working directory is taken at its word,
your home directory included.

## Tools

| Tool | What it does |
| --- | --- |
| `list_data(directory?)` | the data files under the roots, with sizes |
| `describe_data(path)` | rows, columns, types, ranges and example values |
| `get_contract(path?)` | the contract reference, plus that file's columns |
| `validate_chart(contract, path)` | every problem with a contract, without drawing |
| `render_chart(contract, path)` | the chart as a PNG image, or the errors |

All of them are annotated read-only. A contract that cannot be drawn comes back
as data the model can act on:

```json
{"ok": false, "errors": [{
  "code": "COLUMN_NOT_FOUND",
  "path": "encoding.x.field",
  "message": "...",
  "hint": "...",
  "did_you_mean": ["region"]
}]}
```

For a file like the one behind the other pages, `render_chart` answers a heatmap
contract with this:

![Heatmap of revenue by region and quarter, each cell labelled](images/heatmap.png)

Relative paths are looked up in each root in turn. ISO 8601 date columns in text
files are read as temporal.

## What it will and will not do

The paths and the contract are both written by a model, which may have been
steered by whatever it read, so the server checks them itself.

- **Only inside the roots.** Paths are resolved, symlinks included, before the
  check. `..`, absolute paths elsewhere and symlinks leading out are refused
  with `PATH_OUTSIDE_ROOT`, whether or not the target exists.
- **Only data files.** `.csv`, `.json`, `.ndjson`, `.parquet` and `.pq`,
  regular files under the size limit. Hidden files and directories are not
  read. No pickle, no URLs, no compressed archives.
- **Nothing is written.** A contract with `output.path` is refused.
- **Bounded images.** At most 2000 px per side and 4 million pixels, whatever
  `figsize` and `dpi` say.
- **One at a time.** Calls that load or draw data run serially, because
  matplotlib is not thread-safe.

The limits of that protection:

- It is not a sandbox. The server runs with your user's permissions, and the
  values in a file under a root are sent to the model.
- A hard link inside a root to a file outside it is indistinguishable from a
  file of the root.
- A process that can write inside a root could swap a file for a symlink
  between the check and the read.
- The size limit is on the file, not on the memory needed to load it, and there
  is no time limit on a call. Parquet files are also limited to 20 million
  declared values.
- A text column is read as dates only when every value in it is ISO 8601; one
  that is not leaves the whole column as text.
