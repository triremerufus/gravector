# Network

Gravector runs across three machines. Each plays a distinct role.

## Obscura

Always-home server. The SQLite database lives here at
`/mnt/spike/workspace/source/pantheon-eval/impl-rst/thicket.db`.

Relevant hardware:
- NVIDIA GTX 1080 Ti (8 GB VRAM) — lightweight local inference tier
- LM Studio runs Qwen3.5-9B here for ambient persona presence

The 1080 Ti is not powerful enough for sustained agentic work (Qwen3.5-9B
at 8B parameters forgets state, circular questions). It's the always-on
tier, not the heavy-lifting tier.

## Aperture

DGX Spark. The heavy-lifting tier.

- Gemma 4 31B via vllm, OpenAI-compatible endpoint
- Used for the RST label pass (bottom-up rhetorical summarization)
- ~3.6 tok/s on the 31B model

`label_pass.py` calls Aperture directly:

```python
APERTURE_BASE_URL = "http://<aperture-local-ip>:8000/v1"
APERTURE_MODEL    = "google/gemma-4-31B-it"
```

The actual IP is your local network address for Aperture. On Tailscale,
use the Tailscale IP instead (see lens_access.md).

## Lens

Raspberry Pi 5 (8 GB). The sandboxed opencode host.

Lens is the access point that ties the two accelerators together:
- It can reach Aperture via Tailscale (model inference)
- It can reach Obscura locally (the SQLite DB, via sshfs or direct network)
- Its nftables policy prevents it from reaching anything else

This makes lens a safe place to run an LLM-driven agent on your code:
the model can call the tools it needs and nothing more. See
[lens_access.md](lens_access.md) for the NixOS flake and nftables policy.

## Lucida

Laptop. Claude Code runs here for interactive sessions. CPU embedding
when the full Aperture pipeline isn't needed.

## Summary

```
Lucida (laptop)
  └─ interactive sessions, CPU embedding

Obscura (server, always home)
  ├─ SQLite DB (/mnt/spike)
  ├─ 1080 Ti — lightweight inference
  └─ bus daemon (sentinel.py)

Aperture (DGX Spark)
  └─ Gemma 4 31B via vllm — label pass, heavy inference

Lens (Pi 5, NixOS)
  ├─ opencode sandbox
  ├─ nftables: → Aperture only (Tailscale), → Obscura (local)
  └─ MCP server bridging opencode to thicket DB
```
