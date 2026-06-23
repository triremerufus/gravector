# Exposing the Ingest Pipeline to opencode via MCP

## How opencode permissions work

opencode uses a rule-based permission system defined in `~/.config/opencode/opencode.json`
under the `permission` key. Rules are per-tool and evaluated in order.

The named tools (permissions) are:
- `read`      — file reading
- `edit`      — file writing/editing (covers both new files and patches)
- `bash`      — shell command execution
- `glob`      — filesystem globbing
- `grep`      — search
- `list`      — directory listing
- `webfetch`  — HTTP fetch
- `websearch` — web search
- `task`      — task/todo management
- `todowrite` — todo writing
- `question`  — prompting the user
- `external_directory` — accessing paths outside the project root

Each tool's value is either:
- A simple action string: `"allow"` | `"deny"` | `"ask"`
- A pattern object: `{ "<glob-pattern>": "allow"|"deny"|"ask", ... }` — for
  tools like `bash` or `read` where you want to restrict by command or path

Example — read-only with bash restricted to specific commands:
```json
{
  "permission": {
    "read":     "allow",
    "edit":     "deny",
    "bash":     { "python3 ingest.py*": "allow", "*": "deny" },
    "glob":     "deny",
    "grep":     "deny",
    "list":     "deny",
    "webfetch": "deny"
  }
}
```

The global default (no permission key) is effectively `"allow"` for everything.
The nftables policy on lens handles the real network boundary — these rules
govern what tools the model can invoke, not what the OS permits.

## Why MCP instead of bash

Exposing the ingest pipeline as raw bash commands has problems:
- The model has to know the right invocation (paths, arguments, Python env)
- No typed parameters — easy to get arguments wrong
- No structured return values — the model parses stdout
- Hard to restrict: allowing `bash` is broad; pattern-matching on commands is fragile

An MCP server solves all of this:
- Tools have typed schemas — the model knows exactly what parameters to pass
- Return values are structured JSON — no parsing
- opencode can be configured to allow `mcp` but deny `bash` entirely
- The server handles DB path, venv, embedder choice internally

## MCP tool design

The server should expose these tools:

### `ingest_text`
```json
{
  "name": "ingest_text",
  "description": "Parse a text document into EDUs, embed them, and store the RST graph in the thicket DB.",
  "parameters": {
    "text":   { "type": "string", "description": "The document text to ingest" },
    "title":  { "type": "string", "description": "Document title" },
    "source": { "type": "string", "description": "Source URL or path (optional)" },
    "db_path":{ "type": "string", "description": "Path to thicket SQLite DB (optional, uses default if omitted)" }
  },
  "returns": {
    "doc_id":     "string",
    "edus":       "number",
    "edu_groups": "number",
    "triples":    "number",
    "embeddings": "number"
  }
}
```

### `label_document`
```json
{
  "name": "label_document",
  "description": "Run the bottom-up label pass over a document's edu_group spans, generating rhetorical summaries via Gemma 4 31B on Aperture.",
  "parameters": {
    "doc_id":  { "type": "string", "description": "Document ID returned from ingest_text" },
    "db_path": { "type": "string", "description": "Path to thicket SQLite DB (optional)" }
  },
  "returns": {
    "doc_id":  "string",
    "labeled": "number"
  }
}
```

### `query_thicket`
```json
{
  "name": "query_thicket",
  "description": "Run a read-only SQL query against the thicket DB.",
  "parameters": {
    "sql":     { "type": "string", "description": "SELECT query" },
    "db_path": { "type": "string", "description": "Path to thicket SQLite DB (optional)" }
  },
  "returns": {
    "rows": "array"
  }
}
```

### `show_hierarchy`
```json
{
  "name": "show_hierarchy",
  "description": "Return the labeled argument hierarchy for a document — spans with rhetorical labels at each level, root down to EDUs.",
  "parameters": {
    "doc_id":  { "type": "string", "description": "Document ID" },
    "db_path": { "type": "string", "description": "Path to thicket SQLite DB (optional)" }
  },
  "returns": {
    "tree": "nested object — each node has id, content, label, span_type, children"
  }
}
```

## MCP server implementation notes

- Protocol: stdio (standard for local MCP — opencode spawns the process, talks JSON-RPC 2.0)
- Language: Python, using the `mcp` package (`pip install mcp`)
- The server imports `schema.open_db`, `ingest.ingest_document`, `label_pass.label_document`
  directly — no HTTP, no subprocess
- Default DB path: `/mnt/spike/workspace/source/pantheon-eval/impl-rst/thicket.db`
  (lives on Obscura; lens would need sshfs or a local copy)
- Embedder: `StubEmbedder` by default; `TransformersEmbedder` if model is cached
- Label pass calls Aperture (Gemma 4 31B at 100.86.66.37:8000) — lens's nftables
  already permits this on tailscale0

## opencode config when using MCP

Once the MCP server is registered, restrict opencode to just read/edit and MCP:

```json
{
  "permission": {
    "read":     "allow",
    "edit":     "allow",
    "bash":     "deny",
    "glob":     "deny",
    "grep":     "deny",
    "list":     "deny",
    "webfetch": "deny"
  },
  "mcp": {
    "thicket": {
      "type":    "stdio",
      "command": "python3",
      "args":    ["/path/to/impl-rst/mcp_server.py"]
    }
  }
}
```

The model calls `thicket:ingest_text`, `thicket:label_document`, etc.
without shell or broad filesystem access.
