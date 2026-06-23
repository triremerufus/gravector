# Lens: The Sandboxed Access Point

Lens is a Raspberry Pi 5 (8 GB) running NixOS. Its job is to be a safe
host for an LLM-driven agent (opencode) that needs to reach the two
accelerators — Aperture for model inference, Obscura for the SQLite DB —
and nothing else.

The real security boundary is nftables, not the agent's permission config.
The Pi can't reach the internet from its Tailscale interface even if the
model tries.

---

## NixOS Flake

Lens runs NixOS via the [nvmd/nixos-raspberrypi][nvmd] community flake,
which provides Pi 5-specific modules and a Cachix binary cache so you're
not compiling the world on ARM.

```nix
{
  description = "lens - raspberry pi 5";

  nixConfig = {
    extra-substituters = [ "https://nixos-raspberrypi.cachix.org" ];
    extra-trusted-public-keys = [ "nixos-raspberrypi.cachix.org-1:4iMO9LXa8BqhU+Rpg6LQKiGa2lsNh/j2oiYLNOQ5sPI=" ];
  };

  inputs = {
    nixos-raspberrypi.url = "github:nvmd/nixos-raspberrypi/main";
    nixpkgs.follows = "nixos-raspberrypi/nixpkgs";
  };

  outputs = { self, nixpkgs, nixos-raspberrypi, ... }: {
    nixosConfigurations.lens = nixos-raspberrypi.lib.nixosSystem {
      modules = [
        ({ ... }: {
          imports = with nixos-raspberrypi.nixosModules; [
            raspberry-pi-5.base
            raspberry-pi-5.page-size-16k
          ];
        })
        ./configuration.nix
        ./hardware-configuration.nix
      ];
    };
  };
}
```

The two Pi 5 modules (`base` + `page-size-16k`) handle the kernel, firmware,
and bootloader. Everything application-level goes in `configuration.nix`.

[nvmd]: https://github.com/nvmd/nixos-raspberrypi

---

## Nftables Egress Policy

Lens has two network interfaces: `wlan0` (WiFi) and `tailscale0` (Tailscale
mesh). The policies are different and interdependent.

### wlan0 (WiFi)

Permitted outbound:
- DNS (port 53, UDP + TCP) — name resolution
- HTTPS (port 443, TCP) — Tailscale authentication and package cache
- Tailscale mesh (port 41641, UDP) — Tailscale control and data plane

Everything else: dropped.

**Why wlan0 needs HTTPS:** Tailscale must authenticate over the internet
before the `tailscale0` interface exists. Without `wlan0` HTTPS rules,
Tailscale can never bootstrap after a reboot — chicken-and-egg.

### tailscale0 (Tailscale mesh)

Permitted outbound:
- Aperture at `<aperture-tailscale-ip>:8000` (TCP) — vllm inference endpoint
- Tailscale DNS at `100.100.100.100:53` (UDP) — internal name resolution
- Tailscale mesh (port 41641, UDP) — peer-to-peer data plane

Everything else: dropped.

The agent on lens can call the model on Aperture. It cannot reach the
open internet, cannot reach any other machine on the Tailscale network,
and cannot exfiltrate data anywhere useful.

---

## opencode Sandbox

Lens runs opencode with Gemma 4 31B on Aperture as the default model.
The opencode permission config restricts what tools the model can invoke
(read/edit allowed; bash denied by default); the MCP server exposes
the specific pipeline operations the model needs.

See [impl/sqlite/OPENCODE_TOOLS.md](../impl/sqlite/OPENCODE_TOOLS.md)
for the MCP tool design and opencode configuration.

---

## Operational Notes

The firmware partition (vfat on mmcblk0p1) is fragile:
- `config.txt` is the critical file. `fsck.vfat` can eat it — verify after
  any fsck run.
- `nixos-rebuild switch` writes a new boot generation; if interrupted mid-write
  it can corrupt the firmware partition. Keep a card image backup.
- If `nixos/default/` is corrupted, copy the latest clean `nixos/N-default/`
  to `nixos/default/`.

Killing the opencode TUI hard (not clean exit) can panic the Broadcom WiFi
driver (`brcmfmac`) — hard freeze, requires power cycle.
